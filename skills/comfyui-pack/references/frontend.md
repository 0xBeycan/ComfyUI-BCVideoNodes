# The web extensions and the UI tests

Read when a change touches `src/`, `web/js/` or `tests/ui/`. These rules are part of
`skills/comfyui-pack`.

- Frontend: the public API where the frontend offers one. A call the frontend deprecates with a
  one-to-one replacement moves to it; one it deprecates with none stays, with its reason on the
  line, until the frontend offers one; nothing is rewritten to fit the new API. Every extension
  works in both renderers (classic canvas and Vue nodes). Accepted when the real UI test, in the
  real ComfyUI, passes in both renderers with no warning or error from the pack's frames
  (`alwaysRepeatWarnings`), from the document's opening to its end; the only warnings it accepts
  are the deprecations of those kept calls, each matched to the reason on its line. No stand-in of
  the frontend or of ComfyUI. The reason is written after `deprecated-kept:` (`tests/ui/fixtures.ts`).
- Types: every line of the pack's TypeScript (the web extensions, the UI tests, the configs) is
  typed, and the typecheck (`strict`), oxlint (type-aware, `--deny-warnings`) and oxfmt (`--check`)
  report nothing. No `any`, written or inferred; no `@ts-ignore` or `@ts-expect-error`; no cast
  (`as`) or non-null `!` in place of a check the code does not make. A value whose shape is known
  only at run time (a route's JSON, a saved workflow's values) is `unknown` and narrowed by a check.
  The frontend's types, the page's globals in the UI tests included, come from the published
  `@comfyorg/comfyui-frontend-types`, at the newest version not above the frontend the CI image
  runs (`comfyui-frontend-package` in its ComfyUI's `requirements.txt`). What that package lacks
  is filled on top of it, never beside it, in one declaration file (`src/comfy.d.ts`): the
  frontend's module paths the extensions import (`scripts/app.js` and the like), the packages it
  imports that are not on npm, a member a pack uses that its version does not have yet, a member
  the source keeps private. Each fill is the signature from the frontend's source at the CI
  image's version (not its comments), with the source file and the reason it is there; a fill the
  package comes to cover is removed when its version moves (`docs/architecture/stack.md`,
  Frontend types).
