"""Ensure the acceptance gate rejects false hardware and output claims."""
import copy
import unittest

from hardware_rpc_test import validate_output, validate_placement
from shutdown_inference_test import validate_stream


def placement():
    return {"stages": [dict(stage="INFERENCE_STAGE_" + name,
                            backend="COMPUTE_BACKEND_CUDA", deviceName="test device",
                            deviceId="CUDA0", runtimeVerified=True, cpuCompute=False)
                       for name in ("VISION", "DECODER")]}


def output():
    provenance = placement()
    events = []
    text = "INVOICE 1042 Total USD 125.00 Paid"
    for number in (1, 2):
        base = {"text": text, "selfRef": f"#/texts/{number - 1}", "prov": [{
            "pageNo": number, "charspan": {"end": len(text)},
            "bbox": {"l": 10, "r": 500, "t": 10, "b": 220}}]}
        events.append({"pageDocument": {"pageNo": number, "provenance": provenance,
            "finishReason": "FINISH_REASON_END_TOKEN", "document": {
                "texts": [{"text": {"base": base}}],
                "generationTraces": [{"steps": [{"token": 1}]}]}}})
    texts = [event["pageDocument"]["document"]["texts"][0] for event in events]
    events += [{"document": {"texts": texts, "body": {"children": [
        {"ref": f"#/texts/{n}"} for n in (0, 1)]}}},
        {"complete": {"pages": 2, "pagesOk": 2}}]
    return events


class HardwareChecks(unittest.TestCase):
    def test_hardware_claims(self):
        validate_placement(placement(), "cuda")
        for field, value in (("runtimeVerified", False), ("cpuCompute", True),
                             ("backend", "COMPUTE_BACKEND_CPU"), ("deviceName", "")):
            with self.subTest(field=field):
                broken = placement()
                broken["stages"][0][field] = value
                with self.assertRaises(ValueError):
                    validate_placement(broken, "cuda")
        unknown = placement()
        del unknown["stages"][0]["cpuCompute"]
        with self.assertRaises(ValueError):
            validate_placement(unknown, "cuda")

    def test_missing_vision(self):
        broken = placement()
        broken["stages"] = [broken["stages"][1]]
        with self.assertRaises(ValueError):
            validate_placement(broken, "cuda")

    def test_real_content_and_geometry_required(self):
        validate_output(output(), placement())
        for failure in ("text", "box", "shifted_box", "whole_page_box", "partial", "page", "trailer", "reference"):
            with self.subTest(failure=failure):
                events = copy.deepcopy(output())
                page = events[1]["pageDocument"]
                base = page["document"]["texts"][0]["text"]["base"]
                if failure == "text":
                    base["text"] = "nonempty but wrong"
                elif failure == "box":
                    base["prov"][0]["bbox"]["r"] = 10
                elif failure == "shifted_box":
                    base["prov"][0]["bbox"] = {"l": 600, "r": 950, "t": 10, "b": 220}
                elif failure == "whole_page_box":
                    base["prov"][0]["bbox"] = {"l": 0, "r": 1000, "t": 0, "b": 300}
                elif failure == "partial":
                    page["finishReason"] = "FINISH_REASON_TOKEN_LIMIT"
                elif failure == "page":
                    base["prov"][0]["pageNo"] = 1
                elif failure == "trailer":
                    events[-1]["complete"]["pagesOk"] = 1
                else:
                    events[-2]["document"]["body"]["children"].reverse()
                with self.assertRaises(ValueError):
                    validate_output(events, placement())


class ShutdownChecks(unittest.TestCase):
    shutdown = "ERROR:\n  Code: Unavailable\n  Message: Cancelling all calls\n"

    def test_drain_and_cancellation(self):
        first, second, _, trailer = output()
        self.assertEqual(validate_stream([first, second, trailer], placement(), 2, 0, ""),
                         "complete")
        self.assertEqual(validate_stream([first], placement(), 2, 78, self.shutdown),
                         "cancelled")

    def test_invalid_completion(self):
        first, second, folded, trailer = output()
        for events in ([first, second], [first, trailer], [first, first, trailer],
                       [first, trailer, second], [first, second, trailer, trailer],
                       [first, folded, trailer], [first, {"pageFailure": {}}, trailer]):
            with self.subTest(events=events), self.assertRaises(ValueError):
                validate_stream(events, placement(), 2, 0, "")
        for key in ("pages", "pagesOk", "pagesFailed"):
            _, _, _, bad = output()
            bad["complete"][key] = 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_stream([first, second, bad], placement(), 2, 0, "")

    def test_invalid_cancellation(self):
        first, second, folded, trailer = output()
        for events in ([], [second], [first, second], [first, trailer],
                       [first, second, trailer], [folded], [{"pageFailure": {}}]):
            with self.subTest(events=events), self.assertRaises(ValueError):
                validate_stream(events, placement(), 2, 78, self.shutdown)
        for code, error in ((78, ""), (1, self.shutdown), (-9, self.shutdown),
                            (78, self.shutdown.replace("Cancelling all calls", "EOF"))):
            with self.subTest(code=code, error=error), self.assertRaises(ValueError):
                validate_stream([first], placement(), 2, code, error)

    def test_every_page_is_checked_in_both_outcomes(self):
        for failure in ("text", "provenance", "traces", "finish", "failure"):
            first, second, _, trailer = output()
            page = second["pageDocument"]
            if failure == "text":
                base = page["document"]["texts"][0]["text"]["base"]
                base["text"] = base["text"].replace("USD", "EUR")
            elif failure == "provenance":
                page["provenance"] = {}
            elif failure == "traces":
                page["document"]["generationTraces"] = []
            elif failure == "finish":
                page["finishReason"] = "FINISH_REASON_TOKEN_LIMIT"
            else:
                second = {"pageFailure": {}}
            with self.subTest(failure=failure, outcome="complete"), self.assertRaises(ValueError):
                validate_stream([first, second, trailer], placement(), 2, 0, "")
            with self.subTest(failure=failure, outcome="cancelled"), self.assertRaises(ValueError):
                validate_stream([first, second], placement(), 3, 78, self.shutdown)


if __name__ == "__main__":
    unittest.main()
