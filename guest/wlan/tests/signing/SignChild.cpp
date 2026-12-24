// The test's kext (Makefile): its one class, whose vtable the build signs.
#include "SignChild.hpp"

#include <mach/kmod.h>
#include <mach/mach_types.h>

SignChild::~SignChild() {}
void SignChild::open(SignRoot *) {}
#ifndef SIGN_WRONG
int SignChild::answer(unsigned long)
#else
int SignChild::answer(unsigned int)
#endif
{
	return 0;
}
void SignChild::own() {}

extern "C" {
static kern_return_t signStart(kmod_info_t *, void *) { return KERN_FAILURE; }
static kern_return_t signStop(kmod_info_t *, void *) { return KERN_SUCCESS; }
KMOD_EXPLICIT_DECL(ai.aneesiqbal.SignChild, "1.0.0", signStart, signStop)
}
