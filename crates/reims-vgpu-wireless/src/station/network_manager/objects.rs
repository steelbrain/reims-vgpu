//! A copy of NetworkManager's objects, as far as a radio needs them, kept by its signals.

use std::collections::HashMap;

use super::bus::Value;

/// A network device.
pub(super) const DEVICE: &str = "org.freedesktop.NetworkManager.Device";
/// What a Wi-Fi device has besides.
pub(super) const WIRELESS: &str = "org.freedesktop.NetworkManager.Device.Wireless";
/// An access point a Wi-Fi device hears.
pub(super) const ACCESS_POINT: &str = "org.freedesktop.NetworkManager.AccessPoint";
/// A connection that is being made, is up or is ending.
pub(super) const ACTIVE: &str = "org.freedesktop.NetworkManager.Connection.Active";
/// A saved connection.
pub(super) const PROFILE: &str = "org.freedesktop.NetworkManager.Settings.Connection";

const KEPT: [&str; 5] = [DEVICE, WIRELESS, ACCESS_POINT, ACTIVE, PROFILE];

type Properties = HashMap<String, Value>;

/// The objects by their paths, each with its interfaces' properties.
#[derive(Default)]
pub(super) struct Objects(HashMap<String, HashMap<String, Properties>>);

impl Objects {
    /// All there are, from GetManagedObjects' answer.
    pub(super) fn all(objects: Value) -> Objects {
        let mut all = Objects::default();
        for (path, interfaces) in objects.entries() {
            all.added(path, interfaces);
        }
        all
    }

    /// Interfaces that came to the object `path`, with it or later.
    pub(super) fn added(&mut self, path: String, interfaces: Value) {
        let kept: Vec<_> = interfaces
            .entries()
            .filter(|(name, _)| KEPT.contains(&name.as_str()))
            .map(|(name, properties)| (name, properties.entries().collect()))
            .collect();
        if !kept.is_empty() {
            self.0.entry(path).or_default().extend(kept);
        }
    }

    /// Interfaces the object `path` has no more.
    pub(super) fn removed(&mut self, path: &str, interfaces: &[Value]) {
        if let Some(object) = self.0.get_mut(path) {
            for name in interfaces.iter().filter_map(Value::text) {
                object.remove(name);
            }
            if object.is_empty() {
                self.0.remove(path);
            }
        }
    }

    /// New values of an interface's properties.
    pub(super) fn changed(&mut self, path: &str, interface: &str, properties: Value) {
        if let Some(object) = self.0.get_mut(path)
            && let Some(old) = object.get_mut(interface)
        {
            old.extend(properties.entries());
        }
    }

    /// The new value of one property.
    pub(super) fn set(&mut self, path: &str, interface: &str, name: &str, value: Value) {
        if let Some(object) = self.0.get_mut(path)
            && let Some(properties) = object.get_mut(interface)
        {
            properties.insert(name.to_owned(), value);
        }
    }

    pub(super) fn has(&self, path: &str, interface: &str) -> bool {
        self.0.get(path).is_some_and(|o| o.contains_key(interface))
    }

    pub(super) fn get(&self, path: &str, interface: &str, name: &str) -> Option<&Value> {
        self.0.get(path)?.get(interface)?.get(name)
    }

    pub(super) fn number(&self, path: &str, interface: &str, name: &str) -> Option<i64> {
        self.get(path, interface, name)?.number()
    }

    /// The object a property names; None where it names none (`/`).
    pub(super) fn object(&self, path: &str, interface: &str, name: &str) -> Option<&str> {
        let object = self.get(path, interface, name)?.text()?;
        (object != "/").then_some(object)
    }

    /// The paths of the objects that have `interface`, in no order.
    pub(super) fn with<'a>(&'a self, interface: &'a str) -> impl Iterator<Item = &'a str> {
        let has = move |object: &&HashMap<String, Properties>| object.contains_key(interface);
        let objects = self.0.iter().filter(move |(_, object)| has(object));
        objects.map(|(path, _)| path.as_str())
    }
}
