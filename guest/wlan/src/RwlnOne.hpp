/*
 * The one AWDL interface an adapter has at a time, from before it is made until its memory at the
 * device is freed. macOS's family lets go of the gate inside many of its calls, and an interface is
 * made and ended by such calls: the gate alone does not keep two threads apart there, so this says who
 * does either. Whoever is told to make it or to end it is the only one that does.
 *
 * Every method is called under the adapter's gate. Nothing here needs the kernel, so the native
 * tests run it (tests/one_test.cpp).
 */

#pragma once

template <typename Child> class RwlnOne {
public:
	// Whether the caller is to make one, and then to say so (made() or gone()).
	bool begins()
	{
		if (state != None || closed)
			return false;
		state = Making;
		return true;
	}

	// There is an object of it, which the device's interrupt and macOS's requests reach from here on.
	void shows(Child *made) { child = made; }
	Child *now() const { return child; }

	// It is made. False: it was to end meanwhile (`over`: by its own account), and its maker ends it.
	bool made(bool over)
	{
		state = over || closed ? Going : Live;
		return state == Live;
	}

	// `which` is to end, or whichever there is as the adapter goes (null), which makes none after it.
	// What the caller is to end, and then to say so (gone()): null where there is none, where another
	// ends it, and where it is being made, whose maker ends it.
	Child *ends(const Child *which)
	{
		if (!which)
			closed = true;
		if (state != Live || (which && which != child))
			return nullptr;
		state = Going;
		return child;
	}

	// Nothing of it is left, and another may be made.
	void gone()
	{
		child = nullptr;
		state = None;
	}
	bool none() const { return state == None; }

private:
	enum State { None, Making, Live, Going };
	State state = None;
	Child *child = nullptr;
	bool closed = false;
};
