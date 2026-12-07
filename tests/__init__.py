import os

# Unit tests use the built-in settings (settings.DEFAULTS), never the team's config.toml,
# so editing that file can't change test results. Subprocesses inherit this.
os.environ["COURSE_RAG_CONFIG"] = "none"
