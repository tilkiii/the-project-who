#!/bin/sh
# Install the who?? git hooks (commit-msg, pre-push) into this clone.
set -e
ROOT=$(git rev-parse --show-toplevel)
HOOKS=$(git rev-parse --git-path hooks)
for hook in commit-msg pre-push; do
    cp "$ROOT/scripts/git-hooks/$hook" "$HOOKS/$hook"
    chmod +x "$HOOKS/$hook"
    echo "installed $HOOKS/$hook"
done
