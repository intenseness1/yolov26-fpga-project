# How the resize optimization evolved

The earlier 32-bit buffered resize reused input rows and reduced the output loop's initiation interval. On the 320 bus fixture, loading complete rows over a 32-bit AXI port outweighed the faster output loop. The narrower portrait benefited from the row cache.

The first 128-bit design loaded four source pixels per transfer. Vitis scheduled its output loop at II = 2 because the generated accesses contended for the row buffers. The final design addresses even and odd banks explicitly, giving each bank two reads and restoring II = 1. The wider interface uses more BRAM. The [final report](VITIS_HLS_REPORT.md) gives the baseline and selected measurements.
