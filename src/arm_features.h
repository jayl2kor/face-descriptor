#pragma once
#ifdef FD_ARM_FP16
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif
namespace fd {
inline bool use_half() {
#ifdef FD_ARM_FP16
    constexpr unsigned long required = HWCAP_FPHP | HWCAP_ASIMDHP;
    static const bool available = (getauxval(AT_HWCAP) & required) == required;
    return available;
#else
    return false;
#endif
}

} // namespace fd
