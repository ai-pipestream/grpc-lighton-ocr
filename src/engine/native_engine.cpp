#include "engine/native_engine.h"
#include "engine/inference_control.h"
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <vector>
#include <unordered_map>
#include <array>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <openssl/sha.h>
#include "engine/placement.h"
#include "ggml-backend.h"
#include <openssl/evp.h>
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "stb_image.h"
#include "vision/openvino_encoder.h"
extern "C" bool lighton_ggml_submission_failed();
extern "C" void lighton_ggml_set_observer(
    void (*observer)(ggml_backend_t, ggml_tensor*, void*), void* data);
namespace lighton {
namespace {
using Clock = std::chrono::steady_clock;
using detail::Control;
// The ggml CPU backend calls its abort callback once after every node it
// computes, so the call count is the number of decoder nodes the CPU ran.
struct DecodeWatch {
  Control* control;
  uint64_t cpu_nodes = 0;
};
bool abort_decode(void* p) {
  auto* watch = static_cast<DecodeWatch*>(p);
  ++watch->cpu_nodes;
  return watch->control->stop();
}
void verify(const std::string& file, const char* expected) {
  std::ifstream in(file, std::ios::binary);
  if (!in) throw std::runtime_error("missing configured model artifact: " + file);
  std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> context(EVP_MD_CTX_new(), EVP_MD_CTX_free);
  if (!context || EVP_DigestInit_ex(context.get(), EVP_sha256(), nullptr) != 1)
    throw std::runtime_error("model artifact SHA256 initialization failed");
  std::array<char, 65536> bytes;
  while (in.read(bytes.data(), bytes.size()) || in.gcount())
    if (EVP_DigestUpdate(context.get(), bytes.data(), static_cast<size_t>(in.gcount())) != 1)
      throw std::runtime_error("model artifact SHA256 update failed");
  if (!in.eof()) throw std::runtime_error("model artifact read failed: " + file);
  unsigned char digest[SHA256_DIGEST_LENGTH]; unsigned int size = 0;
  if (EVP_DigestFinal_ex(context.get(), digest, &size) != 1 || size != SHA256_DIGEST_LENGTH)
    throw std::runtime_error("model artifact SHA256 finalization failed");
  std::string hex; const char* digits = "0123456789abcdef";
  for (auto c : digest) { hex += digits[c >> 4]; hex += digits[c & 15]; }
  if (hex != expected) throw std::runtime_error("model artifact SHA256 mismatch: " + file);
}
// Reference page for the startup check on an accelerator: the repository's
// invoice fixture, compiled in. Placement says where a graph ran, not that
// the device computed it correctly, so the device must also read this page.
constexpr unsigned char kReferencePage[] = {
#include "reference_page.inc"
};
constexpr std::string_view kReferenceWords[] = {"INVOICE", "1042", "125.00", "Paid"};
constexpr uint32_t kProbeTokens = 96;
// The variable ggml's OpenVINO backend reads for its compiled-kernel cache;
// the vision encoder uses the same directory.
constexpr char kOpenvinoCacheEnv[] = "GGML_OPENVINO_CACHE_DIR";
// ggml_backend_sched_eval_callback that counts the nodes a scheduler is
// about to compute and asks for none of them.
bool count_nodes(ggml_tensor*, bool ask, void* counter) {
  if (ask) ++*static_cast<uint64_t*>(counter);
  return !ask;
}
}
struct NativeEngine::Impl {
  std::mutex mutex;
  std::string projector;
  EngineInfo info;
  int threads = 2;
  ggml_backend_dev_t device = nullptr;  // nullptr: the ggml CPU backend
  // llama keeps these pointers in the model's parameters, so they live here.
  std::array<ggml_backend_dev_t, 2> devices{};  // explicit list, null-terminated
  std::array<llama_model_tensor_buft_override, 2> on_device{};
  uint64_t decoder_cpu_nodes = 0;  // nodes the ggml CPU backend computed for the decoder
  // Set only on OpenVINO. They outlive the contexts that call them.
  std::unique_ptr<PlacementRecorder> decoder_placement;
  // The vision stage of OpenVINO. mtmd still prepares the page and the
  // prompt there, but its own encoder, which is host code, must not run: this
  // counts the nodes it computed.
  std::unique_ptr<vision::OpenvinoEncoder> encoder;
  uint64_t projector_host_nodes = 0;
  bool encoded = false;  // the encoder ran since the last reset
  detail::EvaluationControl evaluation;
  DeviceSpec spec;
  bool observe_native = true;
  struct Observation {
    StageExecution execution;
    ggml_backend_dev_t cpu_device = nullptr;
    std::unordered_map<ggml_backend_dev_t, bool> cpu_devices;
    void observe(ggml_backend_t backend, ggml_tensor* tensor, ggml_backend_dev_t requested) {
      // Copies/views are not model arithmetic. Device accessibility says
      // nothing about execution, especially for Metal/unified memory.
      if (tensor->op == GGML_OP_NONE || tensor->op == GGML_OP_VIEW ||
          tensor->op == GGML_OP_RESHAPE || tensor->op == GGML_OP_TRANSPOSE ||
          tensor->op == GGML_OP_PERMUTE || tensor->op == GGML_OP_CPY ||
          tensor->op == GGML_OP_CONT || tensor->op == GGML_OP_DUP) return;
      const auto dev = ggml_backend_get_device(backend);
      auto found = cpu_devices.find(dev);
      if (found == cpu_devices.end()) {
        const std::string_view registry = ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev));
        // CUDA get_type queries the driver. Cache classification, never execution
        // counters: one driver query per device/stage/request rather than per op.
        const bool is_cpu = ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU || registry == "BLAS";
        found = cpu_devices.emplace(dev, is_cpu).first;
      }
      const bool cpu = found->second;
      if (cpu) ++execution.cpu_ops;
      else if (dev != requested) ++execution.other_device_ops;
      if (tensor->op == GGML_OP_MUL_MAT || tensor->op == GGML_OP_MUL_MAT_ID) {
        if (cpu) cpu_device = dev;
        if (dev == requested) ++execution.device_matmuls;
      }
    }
  } vision_observation, decoder_observation;
  mutable std::mutex placement_mutex;
  NativePlacementPair last;
  static void observe(ggml_backend_t backend, ggml_tensor* tensor, void* opaque) {
    auto& state = *static_cast<Impl*>(opaque);
    // mtmd and llama use distinct graphs. The caller selects the stage at
    // the encode/eval boundary below through stage-specific callbacks.
    auto& target = state.evaluation.vision_active ? state.vision_observation : state.decoder_observation;
    target.observe(backend, tensor, state.device);
  }
  // OpenVINO has independent evidence: the exported encoder checks the
  // runtime graph and the decoder recorder checks weights and operations.
  // Never infer its placement from mtmd scheduler activity.
  NativePlacementPair snapshot() const {
    if (spec.openvino()) {
      const NativePlacement stage{spec.backend, ggml_backend_dev_description(device), spec.id,
                                  true, spec.id == "CPU"};
      return {stage, stage};
    }
    auto stage = [&](const Observation& observed) {
      const bool cpu = !spec.accelerated();
      const auto actual = cpu ? (observed.cpu_device ? observed.cpu_device :
          ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)) : device;
      return NativePlacement{spec.backend, ggml_backend_dev_description(actual), ggml_backend_dev_name(actual),
                             cpu ? observed.cpu_device != nullptr : observed.execution.device_matmuls > 0,
                             observed.execution.cpu_ops > 0};
    };
    return {stage(vision_observation), stage(decoder_observation)};
  }
  std::unique_ptr<llama_model, decltype(&llama_model_free)> model{nullptr, llama_model_free};
  std::unique_ptr<mtmd_context, decltype(&mtmd_free)> vision{nullptr, mtmd_free};
  void load_vision(const EngineOptions& options);
  llama_context_params context_params();
  // Tokens or embeddings per decoder call. On OpenVINO the prompt of a
  // page goes in as one batch: on the Intel GPU the ggml OpenVINO backend
  // gives a different, incomplete reading when a page's embeddings arrive in
  // several batches (docs/vision-encoder.md).
  int32_t batch_size() const { return spec.openvino() ? static_cast<int32_t>(kContext) : 512; }
  void generate(const mtmd_bitmap* bitmap, uint32_t max_tokens, float temperature,
                Control& control, NativeResult& result);
  int32_t prefill(llama_context* ctx, const mtmd_input_chunks* chunks, llama_pos* past);
  int32_t prefill_page(llama_context* ctx, const mtmd_input_chunk* chunk, llama_pos* past);
  void reset_placement();
  std::string require_device_placement();
  void probe_placement();
};
void NativeEngine::Impl::reset_placement() {
  vision_observation = {};
  decoder_observation = {};
  evaluation.vision_active = false;
  if (decoder_placement) decoder_placement->take();
  decoder_cpu_nodes = 0;
  projector_host_nodes = 0;
  encoded = false;
}
// Throws unless everything recorded since the last reset was on the device.
// Returns the receipt. A no-op on the CPU backend.
std::string NativeEngine::Impl::require_device_placement() {
  if (!spec.accelerated()) return {};
  if (!spec.openvino()) {
    const auto& vision_stage = vision_observation.execution;
    const auto& decoder_stage = decoder_observation.execution;
    vision_stage.require_accelerator("vision");
    decoder_stage.require_accelerator("decoder");
    return "vision: " + std::to_string(vision_stage.device_matmuls) + " device matmuls | decoder: " +
           std::to_string(decoder_stage.device_matmuls) + " device matmuls, no host model computation";
  }
  const PlacementReport decoder_report = decoder_placement->take();
  // The encoder checks its own placement when it compiles a page size and
  // throws there; what is left to check is that it, and not mtmd, encoded.
  const std::string receipt =
      "vision: " + (encoded ? encoder->placement().summary() : std::string("not run")) + ", " +
      std::to_string(projector_host_nodes) + " nodes computed by the host projector | decoder: " +
      decoder_report.summary() + ", " + std::to_string(decoder_cpu_nodes) + " nodes computed by the ggml CPU backend";
  const bool unobserved = !encoded || decoder_report.device_nodes == 0;
  if (projector_host_nodes == 0 && decoder_report.clean() && decoder_cpu_nodes == 0 &&
      !unobserved)
    return receipt;
  const std::string message = "inference left device " + info.device + ": " + receipt;
  std::cerr << "grpc-lighton-ocr placement violation: " << message << '\n';
  throw EngineError(EngineError::inference, message.c_str());
}
// The reference page through the vision encoder, the prefill and the decoder,
// so that a graph the device cannot run, or runs wrongly, stops startup and
// not a request.
void NativeEngine::Impl::probe_placement() {
  auto decoded = mtmd_helper_bitmap_init_from_buf(vision.get(), kReferencePage, sizeof(kReferencePage), false,
                                                  mtmd_helper_init_opt_default());
  std::unique_ptr<mtmd_bitmap, decltype(&mtmd_bitmap_free)> bitmap(decoded.bitmap, mtmd_bitmap_free);
  if (!bitmap) throw std::runtime_error("startup reference page decode failed");
  // The first inference on a GPU compiles every graph; allow for that.
  Control control{Clock::now() + std::chrono::minutes(15), [] { return false; }};
  NativeResult result;
  reset_placement();
  generate(bitmap.get(), kProbeTokens, 0, control, result);
  info.placement = require_device_placement();
  const bool read = result.finish == NativeFinish::end_token &&
      std::ranges::all_of(kReferenceWords, [&](std::string_view word) {
        return result.text.find(word) != std::string::npos;
      });
  if (!read)
    throw std::runtime_error("device " + info.device + " does not reproduce the startup reference page; it read: '" +
                             result.text.substr(0, 160) + "'");
}
NativeEngine::NativeEngine(const EngineOptions& options) : impl_(std::make_unique<Impl>()) {
  // Device first: a missing device must stop startup before any weight is
  // read, and ggml must learn the selection before its registry exists.
  impl_->spec = options.device;
  // Freeze observation policy before registration or loading any weights.
  impl_->observe_native = !options.device.openvino() && options.observe_placement;
  if (options.device.accelerated() && !options.observe_placement)
    throw std::invalid_argument("GRPC_LIGHTON_OBSERVE_PLACEMENT=0 is allowed only on cpu");
  impl_->device = select_device(options.device);
  impl_->threads = options.threads;
  const ModelArtifacts& artifacts = artifacts_for(options.device);
  const std::string text = options.directory + "/" + artifacts.model;
  impl_->projector = options.directory + "/" + artifacts.projector;
  verify(text, artifacts.model_sha256); verify(impl_->projector, artifacts.projector_sha256);
  impl_->info = {describe_device(options.device, impl_->device), artifacts.model_sha256,
                 artifacts.projector_sha256, {}, {}};
  static std::once_flag initialized;
  std::call_once(initialized, [] { llama_backend_init(); });
  const bool accelerated = impl_->device != nullptr;
  // An explicit list in both modes: llama never picks a device by itself.
  impl_->devices = {impl_->device, nullptr};
  auto params = llama_model_default_params();
  params.devices = impl_->devices.data();
  if (!options.device.openvino()) params.split_mode = LLAMA_SPLIT_MODE_NONE;
  params.n_gpu_layers = accelerated ? -1 : 0;  // negative: every layer
  if (accelerated) {
    // llama keeps the input layer in host memory unless told otherwise.
    impl_->on_device = {{{"^token_embd\\.weight$", ggml_backend_dev_buffer_type(impl_->device)},
                         {nullptr, nullptr}}};
    params.tensor_buft_overrides = impl_->on_device.data();
  }
  impl_->model.reset(llama_model_load_from_file(text.c_str(), params));
  if (!impl_->model) throw std::runtime_error("native model load failed");
  impl_->load_vision(options);
  if (accelerated) impl_->probe_placement();
  impl_->last = impl_->snapshot();
}
llama_context_params NativeEngine::Impl::context_params() {
  auto cp = llama_context_default_params();
  cp.n_ctx = kContext; cp.n_batch = batch_size(); cp.n_ubatch = batch_size();
  cp.n_threads = threads; cp.n_threads_batch = threads;
  if (decoder_placement) {
    cp.cb_eval = PlacementRecorder::on_eval;
    cp.cb_eval_user_data = decoder_placement.get();
  } else {
    evaluation.configure_decoder(cp);
    cp.offload_kqv = cp.op_offload = spec.accelerated();
  }
  return cp;
}
// mtmd prepares the page and prompt everywhere. Only OpenVINO replaces
// the mtmd graph with the exported encoder and uses the decoder recorder.
void NativeEngine::Impl::load_vision(const EngineOptions& options) {
  auto vp = mtmd_context_params_default();
  vp.use_gpu = spec.accelerated() && !spec.openvino();
  vp.device = vp.use_gpu ? device : nullptr;
  vp.warmup = false; vp.n_threads = threads; vp.image_max_tokens = 2048;
  if (spec.openvino()) {
    const std::string xml = options.directory + "/" + kF16Encoder.xml, bin = options.directory + "/" + kF16Encoder.bin;
    verify(xml, kF16Encoder.xml_sha256); verify(bin, kF16Encoder.bin_sha256);
    const char* cache = std::getenv(kOpenvinoCacheEnv);
    // f32: the arithmetic that reproduces the CPU engine's encoder most
    // closely (docs/vision-encoder.md). The encoder is a small part of a page.
    encoder = std::make_unique<vision::OpenvinoEncoder>(vision::EncoderOptions{
        .xml_path = xml,
        .bin_path = bin,
        .device = spec.id,
        .cache_dir = cache == nullptr ? "" : cache,
        .precision = vision::EncoderPrecision::f32});
    info.vision_encoder_sha256 = kF16Encoder.bin_sha256;
    // The recorder never asks for per-node data, so the device receives each
    // graph whole. Cancellation is checked between stages and tokens.
    decoder_placement = std::make_unique<PlacementRecorder>(device);
    vp.cb_eval = count_nodes;
    vp.cb_eval_user_data = &projector_host_nodes;
  } else {
    evaluation.configure_vision(vp);
  }
  vision.reset(mtmd_init_from_file(projector.c_str(), model.get(), vp));
  if (!vision) throw std::runtime_error("native projector load failed");
  if (encoder && encoder->out_hidden() != static_cast<uint32_t>(llama_model_n_embd_inp(model.get())))
    throw std::runtime_error("vision encoder embedding width does not match the text model");
}
// Prefill of one page chunk on an accelerator: the page mtmd prepared goes
// through the exported encoder, and the embeddings into the decoder.
int32_t NativeEngine::Impl::prefill_page(llama_context* ctx, const mtmd_input_chunk* chunk, llama_pos* past) {
  uint32_t width = 0, height = 0;
  const float* pixels = mtmd_image_tokens_get_pixels(mtmd_input_chunk_get_tokens_image(chunk), &width, &height);
  if (pixels == nullptr) throw std::runtime_error("native page preprocessing produced no single image");
  std::vector<float> embeddings;
  try {
    embeddings = encoder->encode({pixels, static_cast<size_t>(width) * height * 3}, width, height);
  } catch (const std::exception& error) {
    // Includes a page size the device would not take whole: never the host.
    std::cerr << "grpc-lighton-ocr vision encoder failure: " << error.what() << '\n';
    throw EngineError(EngineError::inference, error.what());
  }
  encoded = true;
  if (embeddings.size() != mtmd_input_chunk_get_n_tokens(chunk) * encoder->out_hidden())
    throw std::runtime_error("vision encoder token count differs from the prompt layout");
  evaluation.active->check();
  return mtmd_helper_decode_image_chunk(vision.get(), ctx, chunk, embeddings.data(), *past, 0, batch_size(), past,
                                        nullptr, nullptr);
}
// The prompt into the decoder. Without an encoder of our own this is
// mtmd_helper_eval_chunks; with one, the same walk with the page chunk
// encoded on the device.
int32_t NativeEngine::Impl::prefill(llama_context* ctx, const mtmd_input_chunks* chunks, llama_pos* past) {
  if (!encoder) return mtmd_helper_eval_chunks(vision.get(), ctx, chunks, 0, 0, batch_size(), true, past);
  const size_t count = mtmd_input_chunks_size(chunks);
  for (size_t i = 0; i < count; ++i) {
    evaluation.active->check();
    const mtmd_input_chunk* chunk = mtmd_input_chunks_get(chunks, i);
    const int32_t status = mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_IMAGE
        ? prefill_page(ctx, chunk, past)
        : mtmd_helper_eval_chunk_single(vision.get(), ctx, chunk, *past, 0, batch_size(), i + 1 == count, past);
    if (status != 0) return status;
  }
  return 0;
}
NativeEngine::~NativeEngine() = default;
const EngineInfo& NativeEngine::info() const { return impl_->info; }
NativePlacementPair NativeEngine::placement() const {
  std::lock_guard lock(impl_->placement_mutex); return impl_->last;
}
NativeResult NativeEngine::infer(std::string_view bytes, uint32_t max_tokens, float temperature,
                                uint32_t width, uint32_t height, std::function<bool()> cancelled) {
  std::unique_lock lock(impl_->mutex, std::try_to_lock);
  if (!lock.owns_lock()) throw EngineError(EngineError::busy, "native engine busy");
  if (!std::isfinite(temperature) || temperature < 0 || temperature > 2 ||
      (temperature > 0 && temperature < 0.01f))
    throw EngineError(EngineError::budget, "invalid sampling temperature");
  if (max_tokens == 0) max_tokens = 512;
  if (max_tokens > kMaxTokens) throw EngineError(EngineError::budget, "token cap exceeds 1024");
  if (bytes.empty() || bytes.size() > 32 * 1024 * 1024)
    throw EngineError(EngineError::bad_image, "invalid image byte size");
  const bool png = bytes.size() >= 8 && bytes.substr(0, 8) == std::string_view("\x89PNG\r\n\x1a\n", 8);
  const bool jpeg = bytes.size() >= 3 && static_cast<unsigned char>(bytes[0]) == 0xff &&
      static_cast<unsigned char>(bytes[1]) == 0xd8 && static_cast<unsigned char>(bytes[2]) == 0xff;
  if (!png && !jpeg) throw EngineError(EngineError::bad_image, "only PNG and JPEG are accepted");
  int w = 0, h = 0, channels = 0;
  if (!stbi_info_from_memory(reinterpret_cast<const unsigned char*>(bytes.data()),
                             static_cast<int>(bytes.size()), &w, &h, &channels) || w <= 0 || h <= 0)
    throw EngineError(EngineError::bad_image, "invalid image header");
  if (static_cast<uint64_t>(w) * h > kMaxPixels || w > 8192 || h > 8192)
    throw EngineError(EngineError::budget, "raster exceeds pixel limit");
  if ((width && width != static_cast<uint32_t>(w)) || (height && height != static_cast<uint32_t>(h)))
    throw EngineError(EngineError::bad_image, "declared raster dimensions disagree");
  NativeResult result{{}, {}, static_cast<uint32_t>(w), static_cast<uint32_t>(h), 0, {}};
  Control control{Clock::now() + std::chrono::seconds(60), std::move(cancelled)};
  control.check();
  auto decoded = mtmd_helper_bitmap_init_from_buf(impl_->vision.get(),
      reinterpret_cast<const unsigned char*>(bytes.data()), bytes.size(), false, mtmd_helper_init_opt_default());
  std::unique_ptr<mtmd_bitmap, decltype(&mtmd_bitmap_free)> bitmap(decoded.bitmap, mtmd_bitmap_free);
  if (!bitmap) throw EngineError(EngineError::bad_image, "native image-buffer decode failed");
  impl_->reset_placement();
  impl_->generate(bitmap.get(), max_tokens, temperature, control, result);
  // Includes every decode step and partial-output exits. Never publish a
  // rejected page or let an interrupted request overwrite startup evidence.
  detail::finalize_placement(result, impl_->last, impl_->placement_mutex, [&] {
    impl_->require_device_placement();
    return impl_->snapshot();
  });
  return result;
}
// Vision encode, prefill and sampling for one decoded page. Fills result and
// sets its finish reason; throws for cancellation and for setup failures.
void NativeEngine::Impl::generate(const mtmd_bitmap* bitmap, uint32_t max_tokens, float temperature,
                                  Control& control, NativeResult& result) {
    evaluation.active = &control;
    // The pinned scheduler submits splits on this calling thread. The
    // observer is thread-local and must be cleared even on cancellation.
    lighton_ggml_set_observer(observe_native ? Impl::observe : nullptr, this);
    struct ClearActive {
      Impl* state;
      ~ClearActive() {
        lighton_ggml_set_observer(nullptr, nullptr);
        state->evaluation.active = nullptr;
      }
    } clear{this};
    auto cp = context_params();
    DecodeWatch watch{&control};
    struct KeepCount { Impl* state; DecodeWatch* watch; ~KeepCount() { state->decoder_cpu_nodes += watch->cpu_nodes; } }
        keep{this, &watch};
    cp.abort_callback = abort_decode; cp.abort_callback_data = &watch;
    auto* vision = this->vision.get();
    control.check();
    // Exact single-user, no-tools, thinking-disabled Qwen3.5 chat-template
    // form. libmtmd expands its media marker into the model's vision tokens.
    std::string prompt = std::string("<|im_start|>user\n") + mtmd_default_marker() +
        "grounding<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    mtmd_input_text text{prompt.c_str(), prompt.size(), true, true};
    std::unique_ptr<mtmd_input_chunks, decltype(&mtmd_input_chunks_free)> chunks(
        mtmd_input_chunks_init(), mtmd_input_chunks_free);
    const mtmd_bitmap* images[] = {bitmap};
    if (mtmd_tokenize(vision, chunks.get(), &text, images, 1))
      throw std::runtime_error("native multimodal tokenization failed");
    if (mtmd_helper_get_n_tokens(chunks.get()) + max_tokens > cp.n_ctx)
      throw EngineError(EngineError::budget, "prompt exceeds context budget");
    // A context per page, on every device. On OpenVINO that also means
    // the device backend compiles the text model's graphs for each page: it
    // frees them with its last instance, which is this context, and reusing
    // them across pages of different sizes crashed it (docs/vision-encoder.md).
    std::unique_ptr<llama_context, decltype(&llama_free)> page_context(
        llama_init_from_model(model.get(), cp), llama_free);
    llama_context* const ctx = page_context.get();
    if (ctx == nullptr) throw std::runtime_error("native decoder context failed");
    control.check();
    llama_pos past = 0;
    if (detail::checked_native_call(control, [&] { return prefill(ctx, chunks.get(), &past); }) ||
        lighton_ggml_submission_failed()) {
      throw std::runtime_error("native multimodal prefill failed");
    }
    if (observe_native) {
      if (spec.accelerated()) {
        require_device_placement();
      } else if (!vision_observation.cpu_device || !decoder_observation.cpu_device) {
        throw std::runtime_error("model stage did not execute CPU arithmetic");
      }
    }
    try {
    std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> sampler(
        llama_sampler_chain_init(llama_sampler_chain_default_params()), llama_sampler_free);
    if (temperature == 0) {
      llama_sampler_chain_add(sampler.get(), llama_sampler_init_greedy());
    } else {
      llama_sampler_chain_add(sampler.get(), llama_sampler_init_temp(temperature));
      llama_sampler_chain_add(sampler.get(), llama_sampler_init_dist(0));
    }
    const auto* vocab = llama_model_get_vocab(model.get());
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
        llama_batch_ext_init(ctx), llama_batch_ext_free);
    bool complete = false;
    size_t trace_bytes = 0;
    for (uint32_t i = 0; i < max_tokens; ++i) {
      control.check();
      llama_token token = llama_sampler_sample(sampler.get(), ctx, -1);
      control.check();
      const float* logits = llama_get_logits_ith(ctx, -1);
      const int count = llama_vocab_n_tokens(vocab);
      const int top = static_cast<int>(std::max_element(logits, logits + count) - logits);
      double sum = 0;
      for (int j = 0; j < count; ++j) sum += std::exp(double(logits[j]) - logits[top]);
      const double normalizer = logits[top] + std::log(sum);
      const std::string_view raw_piece(llama_vocab_get_text(vocab, token));
      if (raw_piece.size() > kMaxOutputBytes - trace_bytes)
        { result.finish = NativeFinish::output_limit; return; }
      trace_bytes += raw_piece.size();
      result.steps.push_back({static_cast<uint32_t>(token), static_cast<uint32_t>(top),
          llama_vocab_get_text(vocab, token), static_cast<float>(logits[token] - normalizer),
          static_cast<float>(logits[top] - normalizer)});
      if (llama_vocab_is_eog(vocab, token)) {
        if (raw_piece.size() > kMaxOutputBytes - result.raw_text.size())
          { result.finish = NativeFinish::output_limit; return; }
        result.raw_text += raw_piece; complete = true; break;
      }
      std::vector<char> piece(256);
      int n = llama_token_to_piece(vocab, token, piece.data(), piece.size(), 0, true);
      if (n < 0) { if (n < -65536) throw EngineError(EngineError::budget, "token piece too large"); piece.resize(-n); n = llama_token_to_piece(vocab, token, piece.data(), piece.size(), 0, true); }
      if (n < 0) throw std::runtime_error("token decode failed");
      if (result.text.size() + static_cast<size_t>(n) > kMaxOutputBytes)
        { result.finish = NativeFinish::output_limit; return; }
      result.text.append(piece.data(), n); result.raw_text.append(piece.data(), n); ++result.tokens;
      llama_batch_ext_clear(batch.get());
      int index = llama_batch_ext_add_token(batch.get(), 0, token);
      if (index < 0 || !llama_batch_ext_set_pos(batch.get(), index, &past) ||
          !llama_batch_ext_set_output_logits(batch.get(), index, true))
        throw std::runtime_error("native batch setup failed");
      ++past;
      if (detail::checked_native_call(control, [&] {
            return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
          }) || lighton_ggml_submission_failed()) {
        result.finish = NativeFinish::engine_error;
        return;
      }
    }
    result.finish = detail::terminal_finish(control, complete);
    } catch (const EngineError& error) {
      if (error.kind == EngineError::cancelled) throw;
      result.finish = error.kind == EngineError::budget ? NativeFinish::output_limit :
          error.kind == EngineError::deadline ? NativeFinish::deadline : NativeFinish::engine_error;
      return;
    } catch (const std::exception&) {
      result.finish = NativeFinish::engine_error;
      return;
    }
}
}
