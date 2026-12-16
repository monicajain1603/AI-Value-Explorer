import unittest

from llm_pricing import estimate_inference_cost, load_model_pricing


class LLMPriceTests(unittest.TestCase):
    def test_cost_uses_separate_cached_and_uncached_input_rates(self):
        pricing = load_model_pricing(
            """
            {
              "offline-model": {
                "input_usd_per_million_tokens": 1.0,
                "cached_input_usd_per_million_tokens": 0.2,
                "output_usd_per_million_tokens": 3.0
              }
            }
            """
        )
        estimate = estimate_inference_cost(
            "offline-model",
            input_tokens=1000,
            cached_input_tokens=200,
            output_tokens=4000,
            pricing=pricing,
        )
        self.assertAlmostEqual(estimate, 0.01284)

    def test_unconfigured_price_is_unavailable_not_zero(self):
        self.assertIsNone(
            estimate_inference_cost(
                "unpriced-model",
                input_tokens=10,
                cached_input_tokens=0,
                output_tokens=5,
                pricing={},
            )
        )

    def test_invalid_rates_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "all three"):
            load_model_pricing('{"offline-model": {"input_usd_per_million_tokens": 1}}')


if __name__ == "__main__":
    unittest.main()
