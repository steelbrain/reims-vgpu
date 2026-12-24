// SPDX-License-Identifier: GPL-2.0-or-later OR LGPL-3.0-or-later
// Check a class's pure slots against its sibling, a concrete subclass the
// consumer names (docs/manifest.md, "Siblings"). Every pure slot of a vtable
// holds one stub, ___cxa_pure_virtual, so the parent's own table cannot show
// that a release reordered its pure methods at the same class size and slot
// count. A subclass keeps its parent's slot order, so the method the sibling
// has in a slot is the one a caller of the parent reaches there.
#pragma once
#include "Fixup.h"
#include "Manifest.h"

namespace graft {

// Short: the sibling's vtable ends before the slot. Pure: it holds the parent's
// stub there too, or nothing. Shared: it has one body in two of the checked
// slots, so its names cannot tell them apart. Method: no name at the slot's
// body is the consumer's method.
enum class SiblingError { None, Short, Pure, Shared, Method };
struct SiblingFailure {
    SiblingError error = SiblingError::None;
    uint32_t slot = 0;           // the parent's vtable slot
    uint32_t implementation = 0; // the consumer's method there, a string offset
    uint64_t body = 0;           // the sibling's method there, stripped
};

// Check each slot of declared, a class with a sibling, that records the
// consumer's implementation. parentSlots and siblingSlots are the live tables'
// first method words; the caller has checked that the parent's has parentSlots
// words and holds the stub in each of these slots. eachName(address, visit)
// calls visit(name) for each symbol name at address. Slots are stripped before
// use, since arm64e signs them. checked counts the slots that passed.
template <typename EachName>
SiblingFailure checkSibling(const manifest::View &view, const manifest::Class &declared,
                            const uint8_t *parentSlots, const uint8_t *siblingSlots,
                            uint32_t siblingCount, EachName eachName, uint32_t &checked) {
    checked = 0;
    auto word = [](const uint8_t *slots, uint32_t index) {
        uint64_t value;
        memcpy(&value, slots + static_cast<size_t>(index) * 8, 8);
        return fixup::stripCode(value);
    };
    for (uint32_t i = 0; i < declared.slotCount; ++i) {
        auto slot = view.row<manifest::Slot>(view.header().slots, declared.firstSlot + i);
        if (!slot.implementation)
            continue;
        SiblingFailure failure{SiblingError::Short, slot.index, slot.implementation, 0};
        if (slot.index >= siblingCount)
            return failure;
        failure.body = word(siblingSlots, slot.index);
        failure.error = SiblingError::Pure;
        if (!failure.body || failure.body == word(parentSlots, slot.index))
            return failure;
        failure.error = SiblingError::Shared;
        for (uint32_t j = 0; j < i; ++j) {
            auto other = view.row<manifest::Slot>(view.header().slots, declared.firstSlot + j);
            if (other.implementation && word(siblingSlots, other.index) == failure.body)
                return failure;
        }
        bool same = false;
        eachName(failure.body, [&](const char *name) {
            same = same || manifest::sameMethod(name, view.string(slot.implementation));
        });
        failure.error = SiblingError::Method;
        if (!same)
            return failure;
        ++checked;
    }
    return {};
}

} // namespace graft
