// AWDL's interface has one that makes it and one that ends it, in any order of the two (RwlnOne.hpp).
#include "RwlnOne.hpp"
#include "source.hpp"

namespace {

struct Child {};

void twoMakers()
{
	Child first;
	RwlnOne<Child> one;
	check(one.none() && !one.now(), "there is none at first");
	check(one.begins(), "the first that asks makes it");
	check(!one.begins(), "a second that asks meanwhile does not");
	one.shows(&first);
	check(one.now() == &first && !one.begins(), "nor once there is an object of it");
	check(one.made(false), "it stays");
	check(!one.begins() && one.now() == &first, "and there is one");
}

void endWhileMade()
{
	Child child;
	RwlnOne<Child> one;
	one.begins();
	one.shows(&child);
	check(!one.ends(&child), "one that is being made is not ended under its maker");
	check(one.now() == &child, "and stays there for it");
	check(!one.made(true), "whose maker hears that it ends");
	check(!one.ends(&child) && !one.ends(nullptr) && !one.begins(),
	      "nobody else ends it then, or makes another over the rings that go");
	one.gone();
	check(one.none() && !one.now(), "it is gone");
}

void adapterGoes()
{
	Child child;
	RwlnOne<Child> one;
	one.begins();
	check(!one.ends(nullptr) && !one.none(), "the adapter waits for one that is being made");
	one.shows(&child);
	check(!one.made(false), "whose maker ends it");
	one.gone();
	check(one.none() && !one.begins(), "and none is made after that");

	RwlnOne<Child> live;
	live.begins();
	live.shows(&child);
	live.made(false);
	check(live.ends(nullptr) == &child, "one that is there the adapter ends");
	check(!live.ends(&child), "and its own stop, which comes of that, does not again");
	live.gone();

	RwlnOne<Child> empty;
	check(!empty.ends(nullptr) && empty.none() && !empty.begins(), "with none, none is made any more");
}

void macosEnds()
{
	Child old, next;
	RwlnOne<Child> one;
	one.begins();
	one.shows(&old);
	one.made(false);
	check(one.ends(&old) == &old, "one that macOS ends is ended");
	check(one.now() == &old && !one.begins(), "and there until its rings are free");
	one.gone();
	check(one.begins(), "another is made then");
	one.shows(&next);
	one.made(false);
	check(!one.ends(&old) && one.now() == &next, "which a late end of the old one leaves alone");
}

void notMade()
{
	RwlnOne<Child> one;
	one.begins();
	one.gone();
	check(one.begins(), "one that could not be made leaves room for another");
}

// The adapter goes by it: the device's rings are made by the one maker alone, and an interface that
// macOS stops says which it is and ends nothing itself.
void sourceGoesByIt()
{
	const std::string text = sourceOf("ReimsWlanAwdl.cpp");
	const std::string make = functionOf(text, "IOReturn ReimsWlan::makeAwdl(");
	check(make.find("direct.begins()") < make.find("newAwdl(address)") && !has(make, "device."),
	      "the rings are made by the one that makes the interface");
	const std::string made = functionOf(text, "IOReturn ReimsWlan::newAwdl(");
	const size_t publishes = made.find("made->publish()"), shown = made.find("showAwdl(made)");
	check(publishes < shown && shown < made.find("direct.made(made->over())"),
	      "it is made once macOS has it");
	const std::string stop = functionOf(text, "void ReimsWlanAwdl::stop(");
	check(!has(stop, "unpublish()") && stop.find("&stopping, true") < stop.find("dropAwdl(this)"),
	      "an interface that macOS stops leaves the rest to the one that ends it");
	const std::string ends = functionOf(text, "void ReimsWlan::endAwdl(");
	const size_t rings = ends.find("device.awdl.drop()");
	check(ends.find("unpublish()") < rings && rings < ends.find("direct.gone()"),
	      "another is made only once the rings are free");
	for (const char *file : {"ReimsWlan.cpp", "ReimsWlanEthernet.cpp"})
		check(functionOf(sourceOf(file), "void ReimsWlan::stop(").find("stopAwdl()") <
		          functionOf(sourceOf(file), "void ReimsWlan::stop(").find("device.stop()"),
		      "the adapter waits for its AWDL before the device stops");
}

} // namespace

int main()
{
	twoMakers();
	endWhileMade();
	adapterGoes();
	macosEnds();
	notMade();
	sourceGoesByIt();
	std::printf("one_test: OK (%d checks)\n", checks);
	return 0;
}
