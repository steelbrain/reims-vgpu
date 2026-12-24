// Three classes that stand for a family of the kernel's: kernel.txt has their numbers, as a kernel
// built from the right declarations below would have them. The wrong ones make the three mistakes a
// declaration written by hand can hold, with every method still in its slot: a placeholder for a
// name, a method declared in the class below the one that has it, and another parameter. The wrong
// SignMiddle lacks a member too, which its child makes up for: only its own size tells.

#pragma once

class SignRoot {
public:
	virtual ~SignRoot(); // slots 0 and 1
	virtual void open(SignRoot *first); // 2
	virtual int count(unsigned int) const; // 3
#ifndef SIGN_WRONG
	virtual void late(); // 4
#else
	virtual void _RESERVEDSignRoot0();
#endif
};

class SignMiddle : public SignRoot {
public:
	~SignMiddle() override;
#ifndef SIGN_WRONG
	virtual void settle(); // 5

protected:
	unsigned long middle;
#endif
};

class SignParent : public SignMiddle {
public:
	~SignParent() override;
#ifndef SIGN_WRONG
	void settle() override;
	virtual int answer(unsigned long) = 0; // 6
#else
	virtual void settle();
	virtual int answer(unsigned int) = 0;
#endif

protected:
#ifdef SIGN_WRONG
	unsigned long middle;
#endif
	unsigned long parent;
};
