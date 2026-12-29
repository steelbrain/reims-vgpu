//! reims-vgpu: The buffers of a Wayland window.

/// The most buffers a window has. A system that shows one and has taken the next leaves the third
/// to draw in, and most need two.
pub const MOST: usize = 4;

/// A window's buffers, of which the system gives each back once it needs it no more. One of them
/// is always free to draw in: another is made where the system has them all.
///
/// A system may keep a buffer for as long as it likes. KWin gives one back only as it draws the
/// window anew, which it does not for a window that another covers, though it asks for its next
/// frame. So nothing here waits.
#[derive(Debug)]
pub struct Pool<B> {
    /// The one to draw in is the last.
    buffers: Vec<Buffer<B>>,
}

/// One of a window's buffers.
#[derive(Debug)]
pub struct Buffer<B> {
    /// The system's buffer, which holds the frame.
    pub buffer: B,
    /// How many frames ago it was shown: 1 for the last one, and 0 where nothing is known of what
    /// is in it.
    pub age: u8,
}

impl<B> Default for Pool<B> {
    fn default() -> Self {
        Self {
            buffers: Vec::new(),
        }
    }
}

impl<B> Pool<B> {
    /// The buffer to draw the next frame in: of those that are `free` and aren't the last one shown,
    /// the one with the latest frame, which has the least to draw anew, or a `new` one.
    ///
    /// Beyond [`MOST`], the oldest of those the system has is dropped for it. What it shows stays,
    /// as the memory is the system's too, and is not written again.
    pub fn next(&mut self, free: impl Fn(&B) -> bool, new: impl FnOnce() -> B) -> &mut Buffer<B> {
        let next = (0..self.buffers.len())
            .filter(|&i| self.buffers[i].age != 1 && free(&self.buffers[i].buffer))
            .min_by_key(|&i| self.buffers[i].age.wrapping_sub(1));

        let next = match next {
            Some(i) => self.buffers.remove(i),
            None => {
                if self.buffers.len() >= MOST {
                    let oldest = (0..self.buffers.len())
                        .max_by_key(|&i| self.buffers[i].age)
                        .unwrap();
                    drop(self.buffers.remove(oldest));
                }
                Buffer {
                    buffer: new(),
                    age: 0,
                }
            }
        };
        self.buffers.push(next);
        self.current().unwrap()
    }

    /// The buffer that [`Self::next`] gave last.
    pub fn current(&mut self) -> Option<&mut Buffer<B>> {
        self.buffers.last_mut()
    }

    /// Counts the frame in the current buffer as shown. A buffer that no frame needed for as long
    /// as an age can say goes.
    pub fn shown(&mut self) {
        if let Some(current) = self.buffers.last_mut() {
            current.age = 0;
        }
        self.buffers.retain(|buffer| buffer.age < u8::MAX);
        for buffer in &mut self.buffers {
            buffer.age += u8::from(buffer.age > 0);
        }
        if let Some(current) = self.buffers.last_mut() {
            current.age = 1;
        }
    }

    /// How many there are.
    pub fn len(&self) -> usize {
        self.buffers.len()
    }

    /// Whether there are none.
    pub fn is_empty(&self) -> bool {
        self.buffers.is_empty()
    }
}
