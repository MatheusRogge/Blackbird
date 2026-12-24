//! CPU timing scopes. `let _s = scope("name");` adds the time until the guard drops to the
//! calling thread's totals, which the frame loop collects with `take_scopes`.

use std::{cell::RefCell, time::Instant};

thread_local! {
    static TOTALS: RefCell<Vec<(&'static str, f32)>> = const { RefCell::new(Vec::new()) };
}

pub struct Scope {
    name: &'static str,
    start: Instant,
}

/// Times until the guard drops, summed per name on this thread until `take_scopes`.
pub fn scope(name: &'static str) -> Scope {
    Scope { name, start: Instant::now() }
}

impl Drop for Scope {
    fn drop(&mut self) {
        let ms = self.start.elapsed().as_secs_f32() * 1000.0;
        TOTALS.with_borrow_mut(|totals| match totals.iter_mut().find(|(name, _)| *name == self.name) {
            Some((_, total)) => *total += ms,
            None => totals.push((self.name, ms)),
        });
    }
}

/// This thread's scope totals (ms) since the last call, in first-use order.
pub fn take_scopes() -> Vec<(&'static str, f32)> {
    TOTALS.with_borrow_mut(std::mem::take)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sums_per_name_and_drains() {
        for _ in 0..3 {
            let _a = scope("a");
        }
        drop(scope("b"));
        let totals = take_scopes();
        assert_eq!(totals.iter().map(|(n, _)| *n).collect::<Vec<_>>(), ["a", "b"]);
        assert!(take_scopes().is_empty());
    }
}
