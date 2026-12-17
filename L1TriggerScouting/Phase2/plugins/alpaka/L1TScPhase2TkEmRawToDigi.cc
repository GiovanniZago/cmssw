#include "DataFormats/L1ScoutingRawData/interface/SDSRawDataCollection.h"
#include "DataFormats/L1ScoutingSoA/interface/alpaka/BxLookupDevice.h"
#include "DataFormats/L1ScoutingSoA/interface/alpaka/TkEleDeviceCollection.h"
#include "DataFormats/L1ScoutingSoA/interface/alpaka/TkEmDeviceCollection.h"
#include "DataFormats/L1ScoutingSoA/interface/CounterHost.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/EDPutToken.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/Event.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/EventSetup.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/MakerMacros.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/stream/EDProducer.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "L1TriggerScouting/Phase2/interface/L1TScPhase2Common.h"
#include "L1TriggerScouting/Phase2/plugins/alpaka/L1TScPhase2TkEmRawToDigiKernels.h" // modify !

namespace ALPAKA_ACCELERATOR_NAMESPACE::l1sc {

  struct TkEmBxData {
    bx_t bx;
    const data_t *header_ptr;
    const data_t *data_ptr;
    int32_t data_size; // size in terms of data_t words

    // comparison operator for priority queue
    bool operator>(const TkEmBxData &other) const { return bx > other.bx; }
  };

  using TkEmHeap = std::priority_queue<TkEmBxData, std::vector<TkEmBxData>, std::greater<>>;
  
  using namespace ::l1sc;

  class L1TScPhase2TkEmRawToDigi : public stream::EDProducer<> {
  public:
    L1TScPhase2TkEmRawToDigi(const edm::ParameterSet &params)
        : EDProducer<>(params),
          raw_data_token_{consumes(params.getParameter<edm::InputTag>("src"))},
          tkem_token_{produces("tkem")},
          tkele_token_{produces("tkele")},
          tkem_bx_lookup_token_{produces("tkEmBxLookup")},
          tkele_bx_lookup_token_{produces("tkEleBxLookup")},
          nbx_token_{produces("nbx")},
          streams_(params.getParameter<std::vector<uint32_t>>("streams")),
          splitFactor_(params.getParameter<unsigned int>("splitFactor")) {}

    void produce(device::Event &event, const device::EventSetup &event_setup) override {
      // get raw data input
      const auto &raw_data = event.get(raw_data_token_);

      // normalize header & payload
      auto ngoodbx = normalize(raw_data);
      const auto nbx = static_cast<int32_t>(h_data_.size());

      // create bx lookup on the device
      auto bx_lookup_tkem = BxLookupDevice(event.queue(), nbx, nbx + 1);
      auto bx_lookup_tkele = BxLookupDevice(event.queue(), nbx, nbx + 1);

      // initialize device constant memory (called once)
      rtd_kernels_.initialize(event.queue());

      // unpack headers to fill bx and offset of both bx lookup collections
      kernels::decode_headers(event.queue(), h_data_, bx_lookup_tkem, bx_lookup_tkele);

      // create TkEm/TkEle device collections
      auto tkem = TkEmDeviceCollection(event.queue(), tkem_counter_);
      auto tkele = TkEleDeviceCollection(event.queue(), tkele_counter_);

      // decode raw data
      kernels::decode_tkem(event.queue(), 
                          p_data_, 
                          raw_offsets_,
                          bx_lookup_tkem, 
                          bx_lookup_tkele, 
                          tkem, 
                          tkele);

      // store data in the event (device-side products)
      event.emplace(tkem_token_, std::move(tkem));
      event.emplace(tkele_token_, std::move(tkele));
      event.emplace(tkem_bx_lookup_token_, std::move(bx_lookup_tkem));
      event.emplace(tkele_bx_lookup_token_, std::move(bx_lookup_tkele));

      // store nbx
      auto nbx_portable = CounterHost(event.queue(), static_cast<unsigned int>(ngoodbx));
      event.emplace(nbx_token_, std::move(nbx_portable));
    };

    static void fillDescriptions(edm::ConfigurationDescriptions &descriptions) {
      edm::ParameterSetDescription desc;
      desc.add<std::vector<uint32_t>>("streams");
      desc.add<unsigned int>("splitFactor", 1)->setComment("Number of streams per BX");
      desc.add<edm::InputTag>("src");
      desc.addUntracked<int>("environment", static_cast<int>(Environment::kProduction));
      descriptions.addWithDefaultLabel(desc);
    };

    uint32_t normalize(const SDSRawDataCollection &raw_data) {
      h_data_.clear();
      p_data_.clear();

      // instantiate heap
      TkEmHeap tkem_heap;

      // reset counters
      tkem_counter_ = 0;
      tkele_counter_ = 0;

      // loop over input streams
      for (auto stream_id : streams_) {
        const auto &stream = raw_data.FEDData(stream_id);
        const auto chunk_begin = reinterpret_cast<const data_t *>(stream.data());
        const auto chunk_end = reinterpret_cast<const data_t *>(stream.data() + stream.size());

        for (auto ptr = chunk_begin; ptr < chunk_end;) { 
          if (*ptr == 0) {
            ++ptr;
            continue;
          }  // skip empty words

          // extract bx header fields
          bx_t bx = ((*ptr) >> 12) & 0xFFF;
          int32_t nwords = (*ptr) & 0xFFF; // number of 64-bit word inside the current tkEm + tkEle block
          auto negamma = (nwords * 2) / 3;

          // check negamma consistency
          if (negamma < numTkEm) {
            throw cms::Exception("CorruptData")
                << "Invalid number of egamma candidates"
                << " for BX " << bx
                << ": " << negamma;
          }

          // update global tkem and tkele counters
          tkem_counter_ += numTkEm;
          tkele_counter_ += negamma - numTkEm;

          // move past header to get the first payload word
          auto first_tkem = ptr + 1; 

          // check if we are approaching stream buffer end
          const size_t remaining = chunk_end - first_tkem; 
          if (static_cast<size_t>(nwords) > remaining) {
            throw cms::Exception("CorruptData")
                << "TkEm payload exceeds the available RAW buffer"
                << " for BX " << bx
                << ", expected " << nwords
                << " words, available " << remaining;
          }

          // insert heap entry
          tkem_heap.push({bx /*bx number*/, 
                          ptr /*pointer to bx header*/, 
                          first_tkem /*pointer to first payload word*/, 
                          nwords /*number of payload words*/});

          // move to the next bx, the + 1 is needed to move past the header
          ptr += (nwords + 1); 
        }
      }

      if (tkem_heap.empty())
        return 0;

      uint32_t ngoodbx = 0;
      TkEmBxData bx_data = tkem_heap.top();
      h_data_.push_back(*(bx_data.header_ptr));                                               // store header
      p_data_.insert(p_data_.end(), bx_data.data_ptr, bx_data.data_ptr + bx_data.data_size);  // copy payload
      raw_offsets_.push_back(p_data_.size());
      tkem_heap.pop();
      unsigned int nslices = 1;
      while (!tkem_heap.empty()) {
        const auto &bx_data2 = tkem_heap.top();
        if (bx_data2.bx != bx_data.bx) {  // new bx
          if (nslices == splitFactor_)
            ngoodbx++;
          nslices = 1;
          h_data_.push_back(*(bx_data2.header_ptr));           // store header
          raw_offsets_.push_back(p_data_.size());
        } else {                                               // same bx, skip header
          h_data_.back() += (*(bx_data2.header_ptr)) & 0xFFF;  // sum size in header
          nslices++;
        }
        bx_data = bx_data2;
        p_data_.insert(p_data_.end(), bx_data.data_ptr, bx_data.data_ptr + bx_data.data_size);  // copy payload
        tkem_heap.pop();
      }

      if (nslices == splitFactor_)
        ngoodbx++;

      // for raw_offsets_ the prefix scan has already came for free since we were saving 
      // the increasing size of p_data_ vector
      raw_offsets_.push_back(p_data_.size());

      return ngoodbx;
    }

  private:
    // consume host side input data
    const edm::EDGetTokenT<SDSRawDataCollection> raw_data_token_;

    // produce device-side products
    const device::EDPutToken<TkEmDeviceCollection> tkem_token_;
    const device::EDPutToken<TkEleDeviceCollection> tkele_token_;
    const device::EDPutToken<BxLookupDevice> tkem_bx_lookup_token_, tkele_bx_lookup_token_;
    // produce host-side products
    const edm::EDPutTokenT<CounterHost> nbx_token_;

    // utility members
    const std::vector<uint32_t> streams_;
    const unsigned int splitFactor_;  // number of streams per BX

    // temporary storage
    std::vector<data_t> h_data_;
    std::vector<data_t> p_data_;
    std::vector<uint32_t> raw_offsets_; // number of raw data_t words between consecutive BXs
    uint32_t tkem_counter_;
    uint32_t tkele_counter_;

    // kernel
    kernels::L1TScPhase2TkEmRawToDigiKernels rtd_kernels_;
  };

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::l1sc

DEFINE_FWK_ALPAKA_MODULE(l1sc::L1TScPhase2TkEmRawToDigi);