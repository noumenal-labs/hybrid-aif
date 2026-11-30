"""``python -m hybrid_aif.description --write-schema`` writes the checked-in copy of the format's
JSON Schema."""

import json
import sys

from hybrid_aif.description import _schema_path, schema

if "--write-schema" in sys.argv:
    target = _schema_path()
    target.write_text(json.dumps(schema(), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {target}")
else:
    sys.exit("usage: python -m hybrid_aif.description --write-schema")
