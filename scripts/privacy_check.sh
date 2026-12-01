#!/usr/bin/env bash
# Block private information (host names, user ids, home paths, IPs, personal names, e-mails, ...) from entering commits
# that will be pushed to the shared GitHub repo.
#
# The private patterns live OUTSIDE the repo (they are private themselves):
#   $PRIVATE_PATTERNS, default ~/.config/3dgs-private-patterns.txt  (extended regex, case-insensitive, '#' = comment)
# On top of that, any IPv4 address and any e-mail address is flagged, except a small allowlist.
#
# Usage:
#   privacy_check.sh --staged          added lines + paths of the staged changes   (pre-commit hook)
#   privacy_check.sh --msg FILE        a commit message file                        (commit-msg hook)
#   privacy_check.sh --commits A..B    messages, added lines and paths of commits   (pre-push hook)
#   privacy_check.sh --tree REF        every file and path in the tree of REF
#   privacy_check.sh --push            read pre-push stdin and check what would be pushed
# Exit 0 = clean, 1 = private information found, 2 = usage / setup error.
set -uo pipefail
PAT=${PRIVATE_PATTERNS:-$HOME/.config/3dgs-private-patterns.txt}
[ -r "$PAT" ] || { echo "privacy_check: pattern file $PAT not found" >&2; exit 2; }
pats=$(mktemp); trap 'rm -f "$pats"' EXIT
grep -vE '^\s*(#|$)' "$PAT" > "$pats"
ALLOW='^(127\.0\.0\.1|0\.0\.0\.0|255\.255\.255\.[0-9]+|noreply@anthropic\.com|[A-Za-z0-9._%+-]+@users\.noreply\.github\.com|git@github\.com)$'
IPV4='([0-9]{1,3}\.){3}[0-9]{1,3}'
EMAIL='[A-Za-z0-9][A-Za-z0-9._%+-]*@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}'

scan() {  # stdin: text; $1: label. Prints offending lines (truncated), returns 1 if any.
  local label=$1 f hits
  f=$(mktemp); cat > "$f"
  hits=$( grep -nEi -f "$pats" "$f"
          grep -noE "$IPV4|$EMAIL" "$f" | ALLOW="$ALLOW" awk -F: '{m=substr($0, index($0, ":")+1); if (m !~ ENVIRON["ALLOW"]) print "[ip/e-mail] line " $1 ": " m}' )
  rm -f "$f"
  if [ -n "$hits" ]; then
    echo "privacy_check: private information in $label:" >&2
    echo "$hits" | cut -c1-160 | head -20 >&2
    return 1
  fi
  return 0
}

added_lines() { grep -E '^\+' | grep -vE '^\+\+\+ ' || true; }

check_commits() {  # $@: rev-list arguments
  local rc=0 c
  for c in $(git rev-list "$@"); do
    git log -1 --format=%B "$c" | scan "message of ${c:0:10}" || rc=1
    git show --format= -U0 --no-color "$c" | added_lines | scan "changes of ${c:0:10}" || rc=1
    git show --format= --name-only "$c" | scan "paths of ${c:0:10}" || rc=1
  done
  return $rc
}

check_tree() {
  local ref=$1 rc=0
  git ls-tree -r --name-only "$ref" | scan "paths of $ref" || rc=1
  git grep -I -h -e '' "$ref" -- . | scan "files of $ref" || rc=1
  return $rc
}

case "${1:-}" in
  --staged)  rc=0
             git diff --cached -U0 --no-color | added_lines | scan "staged changes" || rc=1
             git diff --cached --name-only | scan "staged paths" || rc=1
             exit $rc ;;
  --msg)     scan "commit message" < "$2"; exit $? ;;
  --commits) shift; check_commits "$@"; exit $? ;;
  --tree)    check_tree "${2:-HEAD}"; exit $? ;;
  --push)    rc=0; z=0000000000000000000000000000000000000000
             while read -r lref lsha rref rsha; do
               [ "$lsha" = "$z" ] && continue                       # deleting a remote branch
               if [ "$rsha" = "$z" ]; then check_commits "$lsha" --not --remotes || rc=1
               else check_commits "$rsha..$lsha" || rc=1; fi
               check_tree "$lsha" || rc=1
             done
             [ $rc = 0 ] || echo "privacy_check: push blocked. Fix the commits (amend / rebase) and push again." >&2
             exit $rc ;;
  *) sed -n '2,15p' "$0"; exit 2 ;;
esac
