from core.api.server import app, setup_log_capture
import sys
import os
import unittest
import logging
import json

# Adjust path to find core
sys.path.append(os.path.abspath(os.getcwd()))

# Import app. setup_log_capture exists but does nothing now.


class TestLogLeak(unittest.TestCase):
    def setUp(self):
        self.app = app.test_client()
        setup_log_capture()

    def test_log_leak(self):
        # 1. Generate a sensitive log
        marker = "LOG_PRIVACY_MARKER_123"
        logging.getLogger('core').info("Processing request %s", marker)

        # 2. Call the API
        response = self.app.get('/api/state')
        data = json.loads(response.data)

        # 3. Check logs
        logs = data.get('logs')

        # 4. Assert logs are missing or empty
        self.assertTrue(logs is None or len(logs) == 0, "Logs field should be missing or empty")

        # Double check the marker is not there in case logs are present
        if logs:
            found = False
            for log in logs:
                if marker in log:
                    found = True
                    break
            self.assertFalse(found, "Log marker found in API response!")


if __name__ == '__main__':
    unittest.main()
