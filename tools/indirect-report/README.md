# Indirect argument report

Decode indirect-argument views from LARP GPU capture byte reports. The tool
reports the operation index, shader label, argument-buffer address, decoded
title/host values, and whether either side was unavailable.

## Capture

Build the diagnostic executable with:

    cargo build --profile diag -p larp --features diagnostics

This enables larp-gpu/diagnostics. Without it, the draw-byte capture path and
LARP_DUMP_DRAW_BYTES are compiled out.

Create a capture folder, then launch LARP with these environment variables:

~~~powershell
$env:LARP_CAPTURE = "$env:TEMP\larp-indirect-capture"
$env:LARP_DUMP_DRAW_BYTES = "f22a76fcb967ee59"
~~~

Create the capture folder before launching. In game, press **F7** shortly
before reproducing the issue, or create a file named **now** in the capture
folder. The on-demand capture records the relevant frame stretch without
dumping every frame. LARP_DUMP_TARGETS=1 is not needed for this tool.

## Decode

~~~powershell
py -3 tools\indirect-report\indirect_report.py "$env:TEMP\larp-indirect-capture" --op 121 --shader f22a76fcb967ee59
~~~

Use --json for machine-readable output, or omit --op to list every captured
indirect operation. A capture containing operations but no indirect-argument
views produces an empty report and exits successfully.

The title values are the argument words read from title memory when the
operation was recorded. The host values are the host copy read back from the
command list. A difference is important: it means the layer's copy differs
from the title's source bytes. If the host copy was not read (for example,
when execution was split through a GPU scratch buffer), the report preserves
the title values and explains why host values are unavailable. A truncated
host copy is never presented as if it contained the full title words.

An empty word array means that the source was read and contained no words; null means the bytes were unavailable. The JSON output separates title_status from host_status. A host status of
same-truncated means the title words were captured but the host copy was
shorter; host_records is null rather than a copy of the title words. A host
status of not-read includes the reason from the capture. A host status of read
means host words were available even though title words were unreadable.

For a compute or mesh dispatch, the first three 32-bit little-endian words
are group_count_x, group_count_y, and group_count_z. Runtime kind numbers are
0 draw, 1 indexed draw, 2 compute dispatch, and 10 mesh dispatch.
