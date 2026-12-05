---
layout: post
title: C++ - [Concurrency 2] Conditional Variables, Jthread
date: 2023-06-02 13:19
subtitle: Conditional Variables, Lost Wakeups, Jthread
comments: true
header-img: img/post-bg-unix-linux.jpg
tags:
  - C++
---

## Conditional Variables

### Vanilla Usage

```cpp
std::unique_lock<std::mutex> lock(mutex_);
cv_.wait(lock, pred);

do_stuff_1();
do_stuff_2();
```

What actually happens

1. `std::unique_lock` locks the mutex.
2. `cv_.wait(!pred())` basically:

```cpp
   std::unique_lock<std::mutex> lk(mutex);
   
   while (!pred()){
    unlock(mutex);    
  sleep_on_cv(mutex);// wakes on notify_one/all or spuriously
  lock(mutex)
   }
   // here it's still locked
   do_stuff_1();
   ```

### Acquire the Mutex Before Notifying: The Lost Wakeup

Say a worker thread waits until a stop is requested (`cv.wait` needs a `std::unique_lock`, not a `std::lock_guard`, because it has to unlock and relock the mutex):

```cpp
// Worker thread
std::unique_lock<std::mutex> lock(m);
cv.wait(lock, [&]() { return stoken.stop_requested(); });
```

And the main thread stops it like this:

```cpp
t.request_stop();
cv.notify_all();
t.join();
```

The stop flag is not protected by `m`, so this can happen:

| Step | Worker thread | Main thread |
| ---- | ------------- | ----------- |
| 1 | Acquires mutex `m` | |
| 2 | Checks predicate → `false` | |
| 3 | Still holds mutex | `request_stop()` → flag is now `true` |
| 4 | Still holds mutex | `notify_all()`: nobody is waiting yet, so it's lost |
| 5 | Releases mutex and enters wait | |
| 6 | Sleeps indefinitely | `join()` blocks forever |

The notification arrived after the predicate check but before the worker started waiting, so the worker never sees it. This is a **lost wakeup**.

The fix is to briefly acquire the mutex between setting the flag and notifying:

```cpp
t.request_stop();

{
    std::lock_guard<std::mutex> lock(m);  // empty critical section
}

cv.notify_all();
t.join();
```

| Step | Worker thread | Main thread |
| ---- | ------------- | ----------- |
| 1 | Acquires mutex `m` | |
| 2 | Checks predicate → `false` | |
| 3 | Still holds mutex | `request_stop()` → flag is now `true` |
| 4 | Still holds mutex | Tries to acquire mutex → blocked |
| 5 | Atomically releases mutex and enters wait | |
| 6 | Waiting | Acquires and releases mutex |
| 7 | Waiting | `notify_all()` |
| 8 | Wakes up, reacquires mutex, predicate → `true` | `join()` |
| 9 | Exits | Join completes |

The worker holds `m` from the predicate check until it is actually waiting (`wait` releases the mutex and starts waiting as one atomic step). So once the main thread gets the mutex, the worker is in one of two states:

- It hasn't checked the predicate yet. Then it will see the flag as `true` and won't wait at all.
- It is already waiting. Then `notify_all()` will wake it.

Either way, the wakeup can't be lost. If the flag is a plain variable that you own, the simpler version of the same rule is to set it while holding the mutex. In C++20, `std::condition_variable_any::wait(lock, stoken, pred)` handles this for a `std::stop_token` for you.

## Jthread (C++20)

The main characteristics of `std::jthread` include:

- Can join itself automatically, or can request to join using `std::stop_token`
- The thread is `movable but not copyable`
- `jthread` can still be controlled using the older style `t.join()` and `t.detach()`

```cpp
#include <thread>
#include <iostream>

// Simple function
void task() {
    std::cout << "Hello from jthread!\n";
}

// Function that accepts stop_token
void cancellable_task(std::stop_token stoken) {
    int i = 0;
    while(!stoken.stop_requested()) {
        std::cout << i++ << " ";
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
}

int main() {
    // Basic usage - auto-joins
    std::jthread t1(task);
    
    // With stop token
    std::jthread t2(cancellable_task);
    std::this_thread::sleep_for(std::chrono::milliseconds(350));
    t2.request_stop();  // Request cancellation. non blocking
    std::cout<<"terminated"<<std::endl;
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    // Both threads automatically joined when they go out of scope. 
    // If no request_stop is issued, the thread will be called with std::stop_token automatically. 
    // Thread destruction at the end will be blocking 
}
```

In a more advanced case, one can control when to stop multiple threads using `std::stop_source`, from an arbitrary thread:

```cpp
#include <thread>
#include <iostream>
#include <chrono>

void worker(std::stop_token stoken, int id) {
    while (!stoken.stop_requested()) {
        std::cout << "Worker " << id << " running\n";
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }
    std::cout << "Worker " << id << " stopped\n";
}

int main() {
    // Create a stop_source manually
    std::stop_source source;
    
    // Create multiple threads that share the same stop mechanism
    std::jthread t1(worker, source.get_token(), 1);
    std::jthread t2(worker, source.get_token(), 2);
    std::jthread t3(worker, source.get_token(), 3);
    
    std::this_thread::sleep_for(std::chrono::seconds(1));
    
    // Stop all threads at once using the shared source
    std::cout << "Requesting stop for all workers\n";
    source.request_stop();
    
    // All threads will stop and auto-join when they go out of scope
}
```

    - `std::stop_token` must be used with `std::stop_source`, but `std::stop_source` could be passed around as reference or value. 
