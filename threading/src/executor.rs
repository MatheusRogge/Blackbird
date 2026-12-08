use std::panic::{self, AssertUnwindSafe};
use std::sync::Mutex;
use std::sync::mpsc::{self, Sender};
use std::thread::{self, JoinHandle};

pub trait Executor: Send + Sync + 'static {
    fn spawn(&self, task: Box<dyn FnOnce() + Send + 'static>);
    fn shutdown(&self);
}

struct DefaultExecutorState {
    task_tx: Option<Sender<Box<dyn FnOnce() + Send + 'static>>>,
    worker: Option<JoinHandle<()>>,
}

pub struct DefaultExecutor {
    state: Mutex<DefaultExecutorState>,
}

impl DefaultExecutor {
    pub fn new() -> Self {
        let (task_tx, task_rx) = mpsc::channel::<Box<dyn FnOnce() + Send + 'static>>();

        let worker = thread::Builder::new()
            .name("executor-worker".into())
            .spawn(move || {
                while let Ok(task) = task_rx.recv() {
                    // The panic hook has already printed the panic; keep serving later tasks.
                    let _ = panic::catch_unwind(AssertUnwindSafe(task));
                }
            })
            .expect("failed to spawn executor worker thread");

        Self {
            state: Mutex::new(DefaultExecutorState {
                task_tx: Some(task_tx),
                worker: Some(worker),
            }),
        }
    }
}

impl Default for DefaultExecutor {
    fn default() -> Self {
        Self::new()
    }
}

impl Executor for DefaultExecutor {
    fn spawn(&self, task: Box<dyn FnOnce() + Send + 'static>) {
        let state = self.state.lock().expect("executor state mutex poisoned");
        if let Some(tx) = &state.task_tx {
            let _ = tx.send(task);
        }
    }

    fn shutdown(&self) {
        let mut state = self.state.lock().expect("executor state mutex poisoned");

        // Drop task_tx so the worker thread exits on next recv()
        state.task_tx = None;
        if let Some(h) = state.worker.take() {
            let _ = h.join();
        }
    }
}

impl Drop for DefaultExecutor {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn worker_survives_a_panicking_task() {
        let executor = DefaultExecutor::new();
        let (tx, rx) = mpsc::channel();
        executor.spawn(Box::new(|| panic!("task failed")));
        executor.spawn(Box::new(move || tx.send(()).unwrap()));
        assert!(rx.recv_timeout(std::time::Duration::from_secs(5)).is_ok());
    }
}
