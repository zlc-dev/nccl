#pragma once

// Keep the transport flag for A/B testing direct reads from non-local FIFOs.
constexpr int ncclZipStageRecv = 0x10;
constexpr bool ncclZipEnableRecvStage = false;
