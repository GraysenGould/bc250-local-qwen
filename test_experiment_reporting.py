import unittest
from summarize_experiments import normalized_ids, normalized_tps, score


class ReportingTests(unittest.TestCase):
    def test_duplicate_length_stop_event(self):
        self.assertEqual(normalized_ids({"token_ids": [1, 2, 2], "tokens": 2}), [1, 2])

    def test_post_eos_tail_not_counted(self):
        row = {"token_ids": [90, 248046, 198], "tokens": 3, "decode_tps": 90}
        self.assertEqual(normalized_ids(row), [90, 248046])
        self.assertEqual(normalized_tps(row), 60)

    def test_json_control_token_is_not_visible_answer(self):
        row = {"prompt_name": "json", "text": '{"primes":[2,3,5,7,11,13,17,19,23,29],"squares":[1,4,9,16,25,36,49,64,81,100],"gcd":6}<|im_end|>\n'}
        self.assertEqual(score(row), "PASS")

    def test_wrong_json_fails(self):
        self.assertEqual(score({"prompt_name": "json", "text": "{}"}), "FAIL")


if __name__ == "__main__":
    unittest.main()
