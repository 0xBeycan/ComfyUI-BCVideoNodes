# A bug found in ComfyUI or its frontend

Read when a change meets a bug in ComfyUI or in its frontend. These rules are part of
`skills/comfyui-pack`.

## The pack's own fix

- The pack fixes the bug for itself where its nodes need it. The fix turns itself off when ComfyUI
  has the upstream fix: it checks for the fix itself (the behaviour the fix changes), so the same
  work never runs twice and nobody has to track it; it may be deleted later, when that code is
  touched anyway.

## Telling the user

- The user is told in one message: what the bug is, where it is (the file and the lines), and the
  pack's fix; then asked whether to report it upstream.
- Nothing is done on GitHub unless the user asks: no search, no fork, no branch, no issue, no pull
  request. Reporting upstream is never part of a change to this pack, a contributor's included.

## When the user asks to report it

- A cheap check first, in a clone of ComfyUI (or ComfyUI_frontend): the one on the machine if
  there is one, fetched first, else a new clone. `git log -L` on the lines that cause it shows the
  commit and pull request that wrote them (on purpose or not), and one `gh pr list --search` on
  that file shows a fix already open or merged.
- The pull request is opened last: its branch waits until the pack's release that carries the fix
  is out, and the pull request links that release (the same fix, already shipped in the pack). The
  two checks above run again just before it is opened. The branch starts from Comfy-Org's `master`
  (`main` for the frontend) and is pushed to a fork; the fork's default branch stays as it is. It
  follows the rules that repo's review bot enforces: its AGENTS.md, the guides its
  `.coderabbit.yaml` names for the touched files, and its pull request template. Its commits carry
  no AI co-author trailer and do not mention AI. A first pull request from the fork runs no CI
  until a maintainer approves it, and waiting runs fail after 30 days, so the pull request asks
  the maintainer of the touched code to approve them.
- A security vulnerability goes the way the repo's security policy says, not into a public pull
  request.
