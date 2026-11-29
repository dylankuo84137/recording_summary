"""List or release the Colab account's VM assignments. Runs under the colab CLI's own Python:

    <colab python> -I colab_assignments.py list              # prints a JSON array of endpoints
    <colab python> -I colab_assignments.py unassign EP ...   # releases each endpoint

Every failure (auth, network) exits non-zero, so the caller can never mistake it for "no VMs".
Not imported by recording_summary itself; colab.py runs it as a separate process.
"""

import json
import sys

from colab_cli.common import state


def main(argv):
    if not getattr(state, "auth_provider", None):
        state.auth_provider = "oauth2"
    if argv == ["list"]:
        print(json.dumps(sorted(a.endpoint for a in state.client.list_assignments())), flush=True)
    elif len(argv) > 1 and argv[0] == "unassign":
        failed = []
        for endpoint in argv[1:]:          # try every one, so one bad endpoint blocks no other
            try:
                state.client.unassign(endpoint)
                print(f"released {endpoint}", flush=True)
            except Exception as e:
                failed.append(endpoint)
                print(f"could not release {endpoint}: {e!r}", file=sys.stderr, flush=True)
        if failed:
            sys.exit(1)
    else:
        sys.exit("usage: colab_assignments.py list | unassign ENDPOINT...")


if __name__ == "__main__":
    main(sys.argv[1:])
