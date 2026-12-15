#pragma once

// Host-backed and indirect receive FIFOs must be staged into local VRAM.
constexpr int ncclZipStageRecv = 0x10;
