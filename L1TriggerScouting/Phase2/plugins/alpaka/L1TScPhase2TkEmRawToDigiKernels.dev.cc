#include "L1TriggerScouting/Phase2/plugins/alpaka/L1TScPhase2TkEmRawToDigiKernels.h"

#include "HeterogeneousCore/AlpakaInterface/interface/prefixScan.h"
#include "HeterogeneousCore/AlpakaInterface/interface/workdivision.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::l1sc::kernels {

  L1TScPhase2TkEmRawToDigiKernels::L1TScPhase2TkEmRawToDigiKernels(Queue& queue) { initialize(queue); }

  // Initialize device constant memory for the kernels.
  // Called only once (thread-safe)
  void L1TScPhase2TkEmRawToDigiKernels::initialize(Queue& queue) {
    std::call_once(init_flag_, [&]() {
      // hw to float conversion: 3.14 / 2^12
      constexpr float host_pi_4096 = alpaka::math::constants::pi / 4096.0f;
      auto view_var = createView(cms::alpakatools::host(), &host_pi_4096, Vec1D{1});
      alpaka::memcpy(queue, kPi4096<Acc1D>, view_var);
    });
  }

  class TkEmRawToDigiKernel {
  public:
    ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                BxLookupDevice::ConstView lookup_tkem,
                                BxLookupDevice::ConstView lookup_tkele,
                                TkEmDeviceCollection::View tkem,
                                TkEleDeviceCollection::View tkele,
                                const data_t *p_data,
                                const uint32_t *raw_offsets) const {
      // get number of bxs
      auto nbx = lookup_tkem.offset().metadata().size() - 1;
      
      // loop over bxs
      for (int32_t idx : cms::alpakatools::uniform_elements(acc, nbx)) {
        // get output offsets in units of candidates
        auto const tkem_offset = lookup_tkem.offset()[idx].offset();
        auto const tkele_offset = lookup_tkele.offset()[idx].offset();

        // advance pointer in p_data by the corresponding raw_offset, expressed in number of 64-bit words we have to skip
        data_t const *p_bx = p_data + raw_offsets[idx];

        // get number of tkem and tkele for the current bx
        auto const ntkem = lookup_tkem.offset()[idx + 1].offset() - tkem_offset;
        auto const ntkele = lookup_tkele.offset()[idx + 1].offset() - tkele_offset;
        auto const negamma = ntkem + ntkele;

        // loop over current memory chunk
        for (uint32_t i = 0; i < negamma; ++i) {
          auto const base = 3 * (i / 2);
          auto const odd = i & 1u;

          uint64_t const datalow = p_bx[base + 2 * odd];
          uint32_t const datahigh = static_cast<uint32_t>(p_bx[base + 1] >> (32 * odd));

          // get flattened 128 bit buffer for the current egamma candidate
          uint128_t const buf = static_cast<uint128_t>(datalow) | (static_cast<uint128_t>(datahigh) << 64);

          // decoding common fields
          auto const hwPt = decodeBits<uint16_t, 1, 16>(buf);
          auto const hwEta = decodeBitsSigned<int16_t, 30, 14>(buf);
          auto const hwPhi = decodeBitsSigned<int16_t, 17, 13>(buf);
          auto const hwIso = decodeBits<uint16_t, 48, 11>(buf);
          auto const quality = decodeBits<uint8_t, 44, 4>(buf);

          if (i < ntkem) {
            auto const outIdx = tkem_offset + i;

            // convert to real values and assign
            tkem.pt()[outIdx] = hwPt * 0.03125f;
            tkem.eta()[outIdx] = hwEta * kPi4096<Acc1D>.get();
            tkem.phi()[outIdx] = hwPhi * kPi4096<Acc1D>.get();
            tkem.isolation()[outIdx] = hwIso * 0.25f;
            tkem.quality()[outIdx] = quality;
          } else {
            auto const outIdx = tkele_offset + i - ntkem;
            
            // tkele Z0 decoding
            auto const hwZ0 = decodeBitsSigned<int16_t, 60, 10>(buf);

            // convert to real values and assign
            tkele.pt()[outIdx] = hwPt * 0.03125f;
            tkele.eta()[outIdx] = hwEta * kPi4096<Acc1D>.get();
            tkele.phi()[outIdx] = hwPhi * kPi4096<Acc1D>.get();
            tkele.isolation()[outIdx] = hwIso * 0.25f;
            tkele.z0()[outIdx] = hwZ0 * 0.05f;
            tkele.charge()[outIdx] = testBit<59>(buf);
          }
        }
      }
    } 
  };

  void decode_tkem(Queue& queue, 
                  std::span<const data_t> p_data, 
                  std::span<const uint32_t> raw_offsets, 
                  BxLookupDevice& bx_lookup_tkem, 
                  BxLookupDevice& bx_lookup_tkele, 
                  TkEmDeviceCollection& tkem, 
                  TkEleDeviceCollection& tkele) {
    // copy payload data to device
    auto p_data_device = alpaka::allocAsyncBuf<data_t, Idx>(queue, static_cast<Idx>(p_data.size()));
    alpaka::memcpy(queue, p_data_device, createView(cms::alpakatools::host(), p_data, p_data.size()));

    // copy raw offsets to device
    auto raw_offsets_device = alpaka::allocAsyncBuf<uint32_t, Idx>(queue, static_cast<Idx>(raw_offsets.size()));
    alpaka::memcpy(queue, raw_offsets_device, createView(cms::alpakatools::host(), raw_offsets, raw_offsets.size()));

    // grid dims can be tuned for performance
    uint32_t threads_per_block = 64;
    uint32_t blocks_per_grid = cms::alpakatools::divide_up_by(tkem.const_view().metadata().size(), threads_per_block);
    auto grid = cms::alpakatools::make_workdiv<Acc1D>(blocks_per_grid, threads_per_block);

    // decode tkem features
    alpaka::exec<Acc1D>(queue, 
                        grid, 
                        TkEmRawToDigiKernel{}, 
                        bx_lookup_tkem.const_view(), 
                        bx_lookup_tkele.const_view(), 
                        tkem.view(),
                        tkele.view(),
                        p_data_device.data(),
                        raw_offsets_device.data());
  }

  void decode_headers(Queue& queue, 
                      std::span<const data_t> h_data, 
                      BxLookupDevice& bx_lookup_tkem, 
                      BxLookupDevice& bx_lookup_tkele) {
    // move host residing data to device memory space
    auto h_data_device = alpaka::allocAsyncBuf<data_t, Idx>(queue, static_cast<Idx>(h_data.size()));
    alpaka::memcpy(queue, h_data_device, createView(cms::alpakatools::host(), h_data, h_data.size()));

    // grid dims can be tuned for performance
    uint32_t threads_per_block = 1024;
    uint32_t const extent = bx_lookup_tkem.view().offset().metadata().size();
    uint32_t blocks_per_grid =
        cms::alpakatools::divide_up_by(extent, threads_per_block);
    auto grid = cms::alpakatools::make_workdiv<Acc1D>(blocks_per_grid, threads_per_block);

    // accumulate buffer with events sizes
    alpaka::exec<Acc1D>(
        queue,
        grid,
        [] ALPAKA_FN_ACC(Acc1D const& acc, data_t* data, BxLookupSoA::View lookup_tkem, BxLookupSoA::View lookup_tkele) {
          if (cms::alpakatools::once_per_grid(acc)) {
            lookup_tkem.offset()[0].offset() = 0;
            lookup_tkele.offset()[0].offset() = 0;
          }

          auto const nbx = lookup_tkem.offset().metadata().size() - 1;
          for (int32_t idx : cms::alpakatools::uniform_elements(acc, nbx)) {
            auto nwords = decodeBits<uint32_t, 0, 12>(data[idx]);
            auto negamma = (nwords * 2) / 3; // each tkEm, tkEle consists in 1.5x 64-bit word
            auto ntkele = negamma - numTkEm; // number of tkEm is always fixed to 12

            // fill tkEm bxLookup
            lookup_tkem.bx()[idx].bx() = decodeBits<uint32_t, 12, 12>(data[idx]);
            lookup_tkem.offset()[idx + 1].offset() = numTkEm;
            
            // fill tkEle bxLookup
            lookup_tkele.bx()[idx].bx() = decodeBits<uint32_t, 12, 12>(data[idx]);
            lookup_tkele.offset()[idx + 1].offset() = ntkele;
          }
        },
        h_data_device.data(),
        bx_lookup_tkem.view(), 
        bx_lookup_tkele.view());

    // tkem prefix sum to build association map used for span extraction and batching
    auto pc = alpaka::allocAsyncBuf<int32_t, Idx>(queue, Vec1D{1});
    alpaka::memset(queue, pc, 0x00);
    alpaka::exec<Acc1D>(queue,
                        grid,
                        cms::alpakatools::multiBlockPrefixScan<uint32_t>{},
                        bx_lookup_tkem.view().offset().offset().data(),
                        bx_lookup_tkem.view().offset().offset().data(),
                        bx_lookup_tkem.view().offset().metadata().size(),
                        blocks_per_grid,
                        pc.data(),
                        alpaka::getPreferredWarpSize(alpaka::getDev(queue)));

    // tkem prefix sum to build association map used for span extraction and batching
    alpaka::memset(queue, pc, 0x00);
    alpaka::exec<Acc1D>(queue,
                        grid,
                        cms::alpakatools::multiBlockPrefixScan<uint32_t>{},
                        bx_lookup_tkele.view().offset().offset().data(),
                        bx_lookup_tkele.view().offset().offset().data(),
                        bx_lookup_tkele.view().offset().metadata().size(),
                        blocks_per_grid,
                        pc.data(),
                        alpaka::getPreferredWarpSize(alpaka::getDev(queue)));
  }
}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::l1sc::kernels