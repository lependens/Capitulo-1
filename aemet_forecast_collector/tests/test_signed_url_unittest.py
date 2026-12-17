"""AEMET signed data links (2026-12-09): accepted, and nothing looser than that. Signatures here are synthetic."""
import unittest

from aemet_forecast_collector.secret_safety import is_safe_aemet_data_url, safe_url

BASE = "https://opendata.aemet.es/opendata/sh/"
SIGNED = BASE + "predic/esp/munici/17703a8d?Expires=1797520689&Signature=yB0-a~b_c__&Key-Pair-Id=K131TSAS"


class SignedUrlTests(unittest.TestCase):
    def test_old_and_signed_links_are_accepted(self):
        for url in (BASE + "1be9d7ec", SIGNED):
            self.assertTrue(is_safe_aemet_data_url(url), url)

    def test_everything_else_is_rejected(self):
        for url in (
            SIGNED.replace("https", "http"),
            SIGNED.replace("opendata.aemet.es", "opendata.aemet.es.example.com"),
            SIGNED.replace("https://", "https://user@"),
            SIGNED.replace("/sh/predic", "/sh/../api"),
            SIGNED.replace("/sh/predic", "/api/predic"),
            SIGNED.replace("17703a8d", "not-an-id"),
            SIGNED + "&api_key=x",
            SIGNED + "&Expires=1",
            SIGNED.replace("&Key-Pair-Id=K131TSAS", ""),
            SIGNED + "#x",
            BASE + "1be9d7ec?token=x",
        ):
            self.assertFalse(is_safe_aemet_data_url(url), url)

    def test_signature_is_not_written_to_metadata(self):
        safe, redacted = safe_url(SIGNED)
        self.assertTrue(redacted)
        self.assertNotIn("Signature", safe)


if __name__ == "__main__":
    unittest.main()
