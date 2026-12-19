//! C ABI：原生动态库与 WASM 模块导出同样的函数，任何语言都可以调用。
//!
//! 约定：
//! - 返回指针的函数失败时返回空指针，返回 `i32` 的函数失败时返回非 0；错误信息由
//!   [`nncoss_runtime_last_error`] 取得（以 NUL 结尾的 UTF-8，下一次调用前有效）。
//! - 宿主传入的字节（JSON、输入、路径）只在调用期间读取，由宿主管理；WASM 宿主先用
//!   [`nncoss_runtime_alloc`] 在模块内存中申请，写入后传指针，用完以 [`nncoss_runtime_free`] 释放。
//! - 加载选项是 JSON 对象（可以为空）：`kind`（Hugging Face 目录必须给出）、`precision`。
//! - 请求是 JSON 对象，字段由模型决定（见 [`nncoss_runtime_model_info`] 的 `request`）。
//! - 结果的 JSON 与字节在 [`nncoss_runtime_result_free`] 之前有效；模型说明在
//!   [`nncoss_runtime_close`] 之前有效。
//!
//! 模型包的来源：原生平台可以给路径（[`nncoss_runtime_open_path`]），或者给一个按位置读字节的
//! 回调（[`nncoss_runtime_open_reader`]）；WASM 模块没有文件系统，由宿主实现导入函数
//! `nncoss_host.read(file: i32, offset: i64, buffer: i32, length: i32) -> i32`（读满返回 0），
//! 再用 `nncoss_runtime_open_host` 打开。整个包也可以放进模块内存（[`nncoss_runtime_open_memory`]，
//! 只适合小模型）。

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::cell::RefCell;
use std::ffi::c_char;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde_json::Value;

use nncoss_nn::Source;
use nncoss_nn::storage::{MemoryStorage, Storage, check_range};

use crate::{Task, open, parse_options};

/// 接口版本：函数或约定不兼容地改变时加 1。
pub const ABI_VERSION: u32 = 1;

thread_local! {
    static LAST_ERROR: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

pub(crate) fn set_error(message: &str) {
    LAST_ERROR.with(|last| {
        let mut last = last.borrow_mut();
        last.clear();
        last.extend(message.bytes().filter(|byte| *byte != 0));
        last.push(0);
    });
}

pub(crate) fn clear_error() {
    LAST_ERROR.with(|last| last.borrow_mut().clear());
}

/// 运行 `function`，把错误与 panic 记成最后的错误，失败时返回 `fallback`。
fn guard<T>(fallback: T, function: impl FnOnce() -> Result<T, String>) -> T {
    match catch_unwind(AssertUnwindSafe(function)) {
        Ok(Ok(value)) => {
            clear_error();
            value
        }
        Ok(Err(message)) => {
            set_error(&message);
            fallback
        }
        Err(_) => {
            set_error("内部错误（panic）");
            fallback
        }
    }
}

/// 宿主传入的字节；空指针只允许长度为 0。
unsafe fn bytes<'a>(pointer: *const u8, length: usize) -> Result<&'a [u8], String> {
    if pointer.is_null() {
        return if length == 0 {
            Ok(&[])
        } else {
            Err("空指针".into())
        };
    }
    if length > isize::MAX as usize {
        return Err("字节长度超出平台上限".into());
    }
    Ok(unsafe { std::slice::from_raw_parts(pointer, length) })
}

unsafe fn text<'a>(pointer: *const u8, length: usize) -> Result<&'a str, String> {
    std::str::from_utf8(unsafe { bytes(pointer, length)? }).map_err(|_| "不是 UTF-8 文本".into())
}

/// 空字节为 null，否则解析成 JSON。
unsafe fn json(pointer: *const u8, length: usize) -> Result<Value, String> {
    let bytes = unsafe { bytes(pointer, length)? };
    if bytes.is_empty() {
        return Ok(Value::Null);
    }
    serde_json::from_slice(bytes).map_err(|error| format!("JSON 无效：{error}"))
}

/// 加载好的模型。
pub struct Model {
    task: Box<dyn Task>,
    info: Vec<u8>,
}

/// 一次请求的结果。
pub struct RunResult {
    json: Vec<u8>,
    bytes: Vec<u8>,
}

fn load(source: Source, options: &Value) -> Result<*mut Model, String> {
    let (kind, options) = parse_options(options)?;
    let task = open(&source, kind.as_deref(), &options)?;
    let info = serde_json::to_vec(&task.info()).map_err(|error| error.to_string())?;
    Ok(Box::into_raw(Box::new(Model { task, info })))
}

#[unsafe(no_mangle)]
pub extern "C" fn nncoss_runtime_abi_version() -> u32 {
    ABI_VERSION
}

/// 最后一次失败的错误信息（以 NUL 结尾的 UTF-8；没有错误时为空字符串）。
#[unsafe(no_mangle)]
pub extern "C" fn nncoss_runtime_last_error() -> *const c_char {
    LAST_ERROR.with(|last| {
        let mut last = last.borrow_mut();
        if last.is_empty() {
            last.push(0);
        }
        last.as_ptr().cast()
    })
}

/// 申请 `length` 字节（清零），供宿主写入参数。失败时返回空指针。
#[unsafe(no_mangle)]
pub extern "C" fn nncoss_runtime_alloc(length: usize) -> *mut u8 {
    guard(std::ptr::null_mut(), || {
        if length == 0 {
            return Ok(std::ptr::NonNull::<u8>::dangling().as_ptr());
        }
        let layout = Layout::array::<u8>(length).map_err(|_| "长度无效".to_string())?;
        let pointer = unsafe { alloc_zeroed(layout) };
        if pointer.is_null() {
            return Err(format!("内存不足（{length} 字节）"));
        }
        Ok(pointer)
    })
}

/// 释放 [`nncoss_runtime_alloc`] 申请的内存（`length` 与申请时相同）。
///
/// # Safety
///
/// `pointer` 来自 `nncoss_runtime_alloc(length)` 且没有释放过。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nncoss_runtime_free(pointer: *mut u8, length: usize) {
    if pointer.is_null() || length == 0 {
        return;
    }
    if let Ok(layout) = Layout::array::<u8>(length) {
        unsafe { dealloc(pointer, layout) };
    }
}

/// 已注册的模型种类（JSON 数组，以 NUL 结尾，一直有效）。
#[unsafe(no_mangle)]
pub extern "C" fn nncoss_runtime_kinds() -> *const c_char {
    static KINDS: std::sync::OnceLock<Vec<u8>> = std::sync::OnceLock::new();
    KINDS
        .get_or_init(|| {
            let mut bytes = serde_json::to_vec(&crate::kinds()).unwrap_or_default();
            bytes.push(0);
            bytes
        })
        .as_ptr()
        .cast()
}

/// 由内存中的整个模型包加载（复制一份；只适合小模型）。
///
/// # Safety
///
/// 指针与长度描述可读的字节（空指针只允许长度为 0）。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nncoss_runtime_open_memory(
    package: *const u8,
    package_length: usize,
    options: *const u8,
    options_length: usize,
) -> *mut Model {
    guard(std::ptr::null_mut(), || {
        let slice = unsafe { bytes(package, package_length)? };
        let mut package = Vec::new();
        package
            .try_reserve_exact(slice.len())
            .map_err(|_| "内存不足，无法复制模型包".to_string())?;
        package.extend_from_slice(slice);
        let options = unsafe { json(options, options_length)? };
        let storage = Arc::new(MemoryStorage::new("内存中的模型包", package));
        load(Source::from_storage(storage)?, &options)
    })
}

/// 由路径加载：模型包，或者 Hugging Face 目录（加载选项中要给出 kind）。只在原生平台上有。
///
/// # Safety
///
/// 指针与长度描述可读的字节；路径是 UTF-8。
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nncoss_runtime_open_path(
    path: *const u8,
    path_length: usize,
    options: *const u8,
    options_length: usize,
) -> *mut Model {
    guard(std::ptr::null_mut(), || {
        let path = Path::new(unsafe { text(path, path_length)? });
        let options = unsafe { json(options, options_length)? };
        load(Source::open(path)?, &options)
    })
}

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
/// 宿主的读取回调：从 `offset` 起读满 `length` 字节到 `buffer`，成功返回 0。
pub type ReadFn = unsafe extern "C" fn(
    context: *mut std::ffi::c_void,
    offset: u64,
    buffer: *mut u8,
    length: usize,
) -> i32;

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
/// 经回调读取的模型包。
struct CallbackStorage {
    context: usize,
    read: ReadFn,
    length: u64,
    name: PathBuf,
}

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
impl Storage for CallbackStorage {
    fn len(&self) -> u64 {
        self.length
    }

    fn read_at(&self, offset: u64, buffer: &mut [u8]) -> Result<(), String> {
        check_range(&self.name, self.length, offset, buffer.len())?;
        let status = unsafe {
            (self.read)(
                self.context as *mut std::ffi::c_void,
                offset,
                buffer.as_mut_ptr(),
                buffer.len(),
            )
        };
        if status == 0 {
            Ok(())
        } else {
            Err(format!(
                "宿主读取 {} 的 {offset}+{} 失败（{status}）",
                self.name.display(),
                buffer.len()
            ))
        }
    }

    fn name(&self) -> &Path {
        &self.name
    }
}

/// 由读取回调加载模型包：`read(context, …)` 按位置提供字节，`length` 为包的总字节数，`name`
/// 用于错误信息。回调在模型关闭前都可能被调用（例如按需读取的嵌入行），可能来自多个线程。
/// 只在原生平台上有（WASM 宿主用 `nncoss_runtime_open_host`）。
///
/// # Safety
///
/// `read` 与 `context` 在模型关闭前有效，且可以从任意线程调用；其余指针与长度描述可读的字节。
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nncoss_runtime_open_reader(
    context: *mut std::ffi::c_void,
    read: Option<ReadFn>,
    length: u64,
    name: *const u8,
    name_length: usize,
    options: *const u8,
    options_length: usize,
) -> *mut Model {
    guard(std::ptr::null_mut(), || {
        let read = read.ok_or("没有读取回调")?;
        let name = unsafe { text(name, name_length)? };
        let options = unsafe { json(options, options_length)? };
        let storage = Arc::new(CallbackStorage {
            context: context as usize,
            read,
            length,
            name: PathBuf::from(if name.is_empty() {
                "宿主的模型包"
            } else {
                name
            }),
        });
        load(Source::from_storage(storage)?, &options)
    })
}

#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
mod host {
    use super::*;

    #[link(wasm_import_module = "nncoss_host")]
    unsafe extern "C" {
        /// 宿主从文件 `file` 的 `offset` 起读满 `length` 字节到模块内存的 `buffer`，成功返回 0。
        #[link_name = "read"]
        fn host_read(file: u32, offset: u64, buffer: *mut u8, length: usize) -> i32;
    }

    /// 由宿主按位置提供字节的模型包。
    pub(super) struct HostStorage {
        pub(super) file: u32,
        pub(super) length: u64,
        pub(super) name: PathBuf,
    }

    impl Storage for HostStorage {
        fn len(&self) -> u64 {
            self.length
        }

        fn read_at(&self, offset: u64, buffer: &mut [u8]) -> Result<(), String> {
            check_range(&self.name, self.length, offset, buffer.len())?;
            let status = unsafe { host_read(self.file, offset, buffer.as_mut_ptr(), buffer.len()) };
            if status == 0 {
                Ok(())
            } else {
                Err(format!(
                    "宿主读取 {} 的 {offset}+{} 失败（{status}）",
                    self.name.display(),
                    buffer.len()
                ))
            }
        }

        fn name(&self) -> &Path {
            &self.name
        }
    }
}

/// WASM：由宿主的导入函数 `nncoss_host.read` 按位置读取模型包。`file` 是宿主自己的文件编号
/// （原样传回给 read），`length` 为包的总字节数，`name` 用于错误信息。
///
/// # Safety
///
/// 指针与长度描述模块内存中可读的字节。
#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nncoss_runtime_open_host(
    file: u32,
    length: u64,
    name: *const u8,
    name_length: usize,
    options: *const u8,
    options_length: usize,
) -> *mut Model {
    guard(std::ptr::null_mut(), || {
        let name = unsafe { text(name, name_length)? };
        let options = unsafe { json(options, options_length)? };
        let storage = Arc::new(host::HostStorage {
            file,
            length,
            name: PathBuf::from(if name.is_empty() {
                "宿主的模型包"
            } else {
                name
            }),
        });
        load(Source::from_storage(storage)?, &options)
    })
}

/// 模型的说明（JSON），在关闭模型前有效；长度见 [`nncoss_runtime_model_info_length`]。
///
/// # Safety
///
/// `model` 来自打开函数且没有关闭。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nncoss_runtime_model_info(model: *const Model) -> *const u8 {
    match unsafe { model.as_ref() } {
        Some(model) => model.info.as_ptr(),
        None => std::ptr::null(),
    }
}

/// # Safety
///
/// 同 [`nncoss_runtime_model_info`]。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nncoss_runtime_model_info_length(model: *const Model) -> usize {
    unsafe { model.as_ref() }.map_or(0, |model| model.info.len())
}

/// 处理一次请求。失败时返回空指针。
///
/// # Safety
///
/// `model` 来自打开函数且没有关闭；其余指针与长度描述可读的字节。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nncoss_runtime_run(
    model: *const Model,
    request: *const u8,
    request_length: usize,
    input: *const u8,
    input_length: usize,
) -> *mut RunResult {
    guard(std::ptr::null_mut(), || {
        let model = unsafe { model.as_ref() }.ok_or("模型为空")?;
        let request = unsafe { json(request, request_length)? };
        let input = unsafe { bytes(input, input_length)? };
        let output = model.task.run(&request, input)?;
        let json = serde_json::to_vec(&output.json).map_err(|error| error.to_string())?;
        Ok(Box::into_raw(Box::new(RunResult {
            json,
            bytes: output.bytes,
        })))
    })
}

/// 流式回调类型：每产生一段增量结果时调用，返回 0 表示继续，非 0 表示提前停止。
pub type StreamCallback = unsafe extern "C" fn(
    context: *mut std::ffi::c_void,
    json: *const u8,
    json_length: usize,
    bytes: *const u8,
    bytes_length: usize,
) -> i32;

/// 流式处理一次请求：每产生一段增量结果调用 `callback`（可为空，为空时等同于 [`nncoss_runtime_run`]），
/// 最终返回完整结果；失败时返回空指针。
///
/// # Safety
///
/// `model` 来自打开函数且没有关闭；其余指针与长度描述可读的字节；`callback`（若非空）在调用期间有效。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nncoss_runtime_run_stream(
    model: *const Model,
    request: *const u8,
    request_length: usize,
    input: *const u8,
    input_length: usize,
    callback: Option<StreamCallback>,
    context: *mut std::ffi::c_void,
) -> *mut RunResult {
    guard(std::ptr::null_mut(), || {
        let model = unsafe { model.as_ref() }.ok_or("模型为空")?;
        let request = unsafe { json(request, request_length)? };
        let input = unsafe { bytes(input, input_length)? };
        let output = match callback {
            Some(callback) => {
                let mut forward = |chunk: &nncoss_nn::task::StreamChunk| {
                    let encoded = serde_json::to_vec(&chunk.json).unwrap_or_default();
                    let status = unsafe {
                        callback(
                            context,
                            encoded.as_ptr(),
                            encoded.len(),
                            chunk.bytes.as_ptr(),
                            chunk.bytes.len(),
                        )
                    };
                    status == 0
                };
                model.task.run_stream(&request, input, &mut forward)?
            }
            None => model.task.run(&request, input)?,
        };
        let json = serde_json::to_vec(&output.json).map_err(|error| error.to_string())?;
        Ok(Box::into_raw(Box::new(RunResult {
            json,
            bytes: output.bytes,
        })))
    })
}

/// 结果的 JSON。
///
/// # Safety
///
/// `result` 来自 [`nncoss_runtime_run`] 且没有释放。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nncoss_runtime_result_json(result: *const RunResult) -> *const u8 {
    unsafe { result.as_ref() }.map_or(std::ptr::null(), |result| result.json.as_ptr())
}

/// # Safety
///
/// 同 [`nncoss_runtime_result_json`]。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nncoss_runtime_result_json_length(result: *const RunResult) -> usize {
    unsafe { result.as_ref() }.map_or(0, |result| result.json.len())
}

/// 结果的字节（没有时长度为 0）。
///
/// # Safety
///
/// 同 [`nncoss_runtime_result_json`]。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nncoss_runtime_result_bytes(result: *const RunResult) -> *const u8 {
    unsafe { result.as_ref() }.map_or(std::ptr::null(), |result| result.bytes.as_ptr())
}

/// # Safety
///
/// 同 [`nncoss_runtime_result_json`]。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nncoss_runtime_result_bytes_length(result: *const RunResult) -> usize {
    unsafe { result.as_ref() }.map_or(0, |result| result.bytes.len())
}

/// # Safety
///
/// `result` 来自 [`nncoss_runtime_run`]，只释放一次（空指针忽略）。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nncoss_runtime_result_free(result: *mut RunResult) {
    if !result.is_null() {
        drop(unsafe { Box::from_raw(result) });
    }
}

/// # Safety
///
/// `model` 来自打开函数，只关闭一次（空指针忽略）。
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nncoss_runtime_close(model: *mut Model) {
    if !model.is_null() {
        drop(unsafe { Box::from_raw(model) });
    }
}
