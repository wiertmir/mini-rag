import os

# Disable telemetry before test collection imports Haystack and initializes its client.
os.environ["HAYSTACK_TELEMETRY_ENABLED"] = "false"
os.environ["DD_TRACE_ENABLED"] = "false"
