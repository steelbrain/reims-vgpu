#pragma once

#include "SignFamily.hpp"

class SignChild : public SignParent {
public:
	~SignChild() override;
	void open(SignRoot *first) override;
#ifndef SIGN_WRONG
	int answer(unsigned long) override;
#else
	int answer(unsigned int) override;
#endif
	virtual void own(); // 7, no slot of the parent's
};
