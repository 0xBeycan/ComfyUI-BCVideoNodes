# Model downloads use aria2 when it is installed

## Status

Accepted

## Context

A model file downloads over one connection. aria2 splits it over several, but it is a system program that pip
cannot install on every platform, and the file it is filling has holes: its size does not say what is fetched.

## Decision

`models/common/download.py` hands a large file to `aria2c` when it is there; without it the plain download runs as
before. aria2's unfinished file has a name of its own, with the file's ETag in it.

Rejected:

- aria2 as a dependency of the pack, and the pack's own download in pieces: as in ComfyUI-BCNodes
  ([its ADR](https://github.com/0xBeycan/ComfyUI-BCNodes/blob/main/docs/architecture/adr/2026-12-10-aria2-when-installed.md)).
- aria2's unfinished file under the plain download's `.part`: the plain download goes on from a `.part`'s size, so it
  would leave the holes in the model, without an error.

## Consequences

- aria2 gets the address a listed host answered with; a redirect it then follows is not checked against the hosts.
- The tests run the real `aria2c`, so CI's image is 1.4.0 or later.
