---
layout: post
title: Electronics - Signal Modulation, Wi-Fi, And Bluetooth
subtitle: AM, FM, PM, BPSK, QPSK, FFT, OFDM, GFSK, Shannon-Hartley Theorem, BLE GATT
date: '2017-06-09 13:19'
header-img: "img/bg-material.jpg"
tags:
    - Electronics
---

## Section 1 - Amplitude Modulation (AM)

Suppose the carrier wave is 20 Hz, and **the modulating signal** is 2 Hz. The **phase** is whatever `θ` is in `sin(θ)`.

We start with a pure sine wave, the carrier:

$$
y(t) = A \sin(2\pi \cdot 20t)
$$

In AM, the amplitude `A` now changes over time, at the modulating frequency:

$$
A(t) = 1 + 0.8 \cos(2\pi \cdot 2t)
$$

So our transmitted signal becomes (remember the 1: it keeps the carrier itself in the signal):

$$
y(t) = [1 + 0.8 \cos(2\pi \cdot 2t)] \sin(2\pi \cdot 20t)
$$

It looks like this:

<div style="text-align: center;">
    <p align="center">
       <figure>
            <img src="/img/waves/am-waveform.svg" style="max-width: 100%;" alt="AM signal: the amplitude of a 20 Hz carrier rises and falls twice per second"/>
       </figure>
    </p>
</div>

To see which frequencies are in it, we use this identity:

$$
\cos(a) \sin(b) = \frac{1}{2} [\sin(b + a) + \sin(b - a)]
$$

With it, the signal becomes:

$$
y(t) = \sin(2\pi \cdot 20t) + 0.4 \sin(2\pi \cdot 22t) + 0.4 \sin(2\pi \cdot 18t)
$$

So now we have 3 frequencies! The two additional ones, 18 Hz and 22 Hz, are called **sidebands**:

<div style="text-align: center;">
    <p align="center">
       <figure>
            <img src="/img/waves/am-spectrum.svg" style="max-width: 100%;" alt="Spectrum of the AM signal: 0.4 at 18 Hz, 1 at 20 Hz and 0.4 at 22 Hz"/>
       </figure>
    </p>
</div>

So the bandwidth required is 22 - 18 = 4 Hz.

If we have multiple modulating signals with different frequencies, each one adds its own pair of sidebands around the carrier.

## Section 2 - Frequency Modulation (FM)

### 2 - 1 Modulate the Phase Instead of the Frequency Directly

Here, the amplitude stays the same, and we want the instantaneous frequency to change:

$$
f(t) = 20 + 4 \cos(2\pi \cdot 2t)
$$

<div style="text-align: center;">
    <p align="center">
       <figure>
            <img src="/img/waves/fm-instantaneous-frequency.svg" style="max-width: 100%;" alt="Instantaneous frequency of the FM signal, between 16 Hz and 24 Hz"/>
       </figure>
    </p>
</div>

To do it, we do **not** transmit `A sin(2π f(t) t)`. Instead, we modulate the phase, which is the integral of the frequency:

$$
\phi(t) = 2\pi \int_0^t f(\tau) \, d\tau = 2\pi \cdot 20t + 2 \sin(2\pi \cdot 2t)
$$

So our transmitted signal becomes:

$$
y(t) = A \sin(\phi(t)) = A \sin(2\pi \cdot 20t + 2 \sin(2\pi \cdot 2t))
$$

In general, with the carrier frequency `f_c`, the modulating frequency `f_m` and the modulation index `β`:

$$
y(t) = A \sin(2\pi f_c t + \beta \sin(2\pi f_m t))
$$

Here, `f_c = 20`, `f_m = 2` and `β = 4 / 2 = 2`, which is the largest frequency change divided by `f_m`.

### 2 - 2 Why Not Modulate the Frequency Directly?

Assume we do substitute it directly:

$$
y(t) = A \sin(2\pi f(t) t) = A \sin(2\pi [20 + 4 \cos(4\pi t)] t)
$$

To see which frequency this really has, we look at the phase `φ(t)` around a time `t_0`. Over a short time `Δt`, its first-order Taylor expansion is:

$$
\phi(t_0 + \Delta t) \approx \phi(t_0) + \phi'(t_0) \Delta t
$$

A sine wave with a constant frequency `f_inst` has the phase:

$$
\phi(t_0 + \Delta t) = \phi(t_0) + 2\pi f_{inst} \Delta t
$$

So around `t_0`, our signal looks like a sine wave whose frequency is the derivative of the phase, divided by `2π`. This is the **instantaneous frequency**:

$$
f_{inst}(t) = \frac{1}{2\pi} \frac{d\phi}{dt}
$$

With direct substitution, `φ(t) = 2π f(t) t`, so the product rule gives us an additional term:

$$
f_{inst}(t) = \frac{1}{2\pi} \frac{d}{dt} [2\pi f(t) t] = f(t) + t f'(t) = 20 + 4 \cos(4\pi t) - 16\pi t \sin(4\pi t)
$$

The additional term `t f'(t)` has a factor `t`, **so the error swings wider and wider over time**. With integration, the derivative simply gives `f(t)` back:

|    Time | Desired frequency | Direct substitution | Integration |
| ------: | ----------------: | ------------------: | ----------: |
| 0.000 s |             24 Hz |               24 Hz |       24 Hz |
| 0.125 s |             20 Hz |            13.72 Hz |       20 Hz |
| 0.250 s |             16 Hz |               16 Hz |       16 Hz |
| 0.375 s |             20 Hz |            38.85 Hz |       20 Hz |
| 0.500 s |             24 Hz |               24 Hz |       24 Hz |
| 0.625 s |             20 Hz |           −11.42 Hz |       20 Hz |
| 0.750 s |             16 Hz |               16 Hz |       16 Hz |
| 0.875 s |             20 Hz |            63.98 Hz |       20 Hz |

But if we modulate the phase, is it more stable? Yes. Our signal is:

$$
y(t) = A \sin(2\pi f_c t + \beta \sin(2\pi f_m t))
$$

So the phase is everything inside the outer sine:

$$
\phi(t) = 2\pi f_c t + \beta \sin(2\pi f_m t)
$$

We differentiate it. By the chain rule, the inner sine gives us a factor `2π f_m`:

$$
\frac{d\phi}{dt} = 2\pi f_c + \beta \cdot 2\pi f_m \cos(2\pi f_m t)
$$

Then we divide by `2π`:

$$
f_{inst}(t) = f_c + \beta f_m \cos(2\pi f_m t) = 20 + 4 \cos(4\pi t)
$$

That is exactly the `f(t)` we wanted. Here, `t` is only inside the cosine, never a factor in front of it. **So the frequency always stays within `β f_m = 4 Hz` of the carrier**, no matter how long we transmit.

### 2 - 3 Which Frequencies Are in an FM Signal?

1. Euler's formula lets us write a sine as the imaginary part of a complex exponential:

   $$
   e^{j\theta} = \cos(\theta) + j \sin(\theta)
   $$

2. So let `z(t)` be the complex signal whose imaginary part is `y(t)`:

   $$
   z(t) = A e^{j(2\pi f_c t + \beta \sin(2\pi f_m t))} = A e^{j 2\pi f_c t} \, e^{j\beta \sin(2\pi f_m t)}
   $$

3. For the second factor, there's a useful identity called the **Jacobi-Anger expansion**, where `J_n` is the Bessel function of the first kind of order `n`:

   $$
   e^{j\beta \sin(x)} = \sum_{n=-\infty}^{\infty} J_n(\beta) e^{jnx}
   $$

4. Substituting it with `x = 2π f_m t`:

   $$
   z(t) = A e^{j 2\pi f_c t} \sum_{n=-\infty}^{\infty} J_n(\beta) e^{jn 2\pi f_m t}
   $$

5. Combining the exponentials and taking the imaginary part:

   $$
   y(t) = A \sum_{n=-\infty}^{\infty} J_n(\beta) \sin(2\pi (f_c + n f_m) t)
   $$

Voila, we decomposed an FM signal into an infinite number of frequencies, spaced `f_m` apart!

For our example, with `A = 1`, the terms from `n = -3` to `n = 3` are:

$$
\begin{aligned}
y(t) \approx{} & -0.1289 \sin(2\pi \cdot 14t) \\
& + 0.3528 \sin(2\pi \cdot 16t) \\
& - 0.5767 \sin(2\pi \cdot 18t) \\
& + 0.2239 \sin(2\pi \cdot 20t) \\
& + 0.5767 \sin(2\pi \cdot 22t) \\
& + 0.3528 \sin(2\pi \cdot 24t) \\
& + 0.1289 \sin(2\pi \cdot 26t)
\end{aligned}
$$

This is what an FM wave looks like. So that the change is easy to see, the frequency here swings by 12 Hz, `f(t) = 20 + 12 sin(2π · 2t)`, instead of the 4 Hz in our example. Where the lower curve is high, the wave is squeezed together, and where it is low, the wave is stretched out:

<div style="text-align: center;">
    <p align="center">
       <figure>
            <img src="/img/waves/frequency-modulation.png" style="max-width: 100%;" alt="FM waveform above its frequency variation, between 8 Hz and 32 Hz"/>
       </figure>
    </p>
</div>

## Section 3 - Phase Modulation (PM)

### 3 - 1 PM Also Changes the Frequency, but Doesn't Integrate the Modulating Signal

Given a modulating signal `m(t)`, PM adds it to the phase, multiplied by a constant `k_p`:

$$
y(t) = A \sin(\underbrace{2\pi f_c t + k_p m(t)}_{\theta(t)})
$$

So its phase is:

$$
\theta(t) = 2\pi f_c t + k_p m(t)
$$

Taking the first derivative, we get the angular frequency, in radians per second:

$$
\dot{\theta}(t) = 2\pi f_c + k_p \dot{m}(t)
$$

Dividing by `2π` converts it to cycles per second:

$$
\boxed{f_{inst}(t) = f_c + \frac{k_p}{2\pi} \dot{m}(t)}
$$

This **is** the instantaneous frequency, measured in Hz.

**For example**, say our carrier wave is:

$$
y_c(t) = \sin(40\pi t)
$$

And our modulating signal is:

$$
m(t) = \sin(4\pi t)
$$

In PM, the phase offset is simply the modulating signal, multiplied by `k_p`. Since `m(t)` stays between -1 and 1, `k_p` is also the maximum phase deviation, here 6 rad:

$$
\Delta\phi(t) = 6 \sin(4\pi t)
$$

So our transmitted signal becomes:

$$
y(t) = \sin(40\pi t + 6 \sin(4\pi t))
$$

**That's it, no integration of the modulating signal!**

<div style="text-align: center;">
    <p align="center">
       <figure>
            <img src="/img/waves/phase-modulation.png" style="max-width: 100%;" alt="PM waveform above its modulating signal"/>
       </figure>
    </p>
</div>

The instantaneous frequency is:

$$
f_{inst}(t) = \frac{1}{2\pi} \frac{d}{dt} [40\pi t + 6 \sin(4\pi t)] = \frac{1}{2\pi} [40\pi + 24\pi \cos(4\pi t)] = 20 + 12 \cos(4\pi t)
$$

So this frequency also fluctuates, between 8 Hz and 32 Hz. The difference is what it follows: in FM, the frequency follows the modulating signal itself, and in PM, it follows the derivative of the modulating signal.

### 3 - 2 PM Is Useful for Digital Communication

For binary data, we can give each bit its own phase offset:

| Bit | Phase offset | Resulting waveform |
| --- | -----------: | ------------------ |
| 0   |           0° | `sin(2π f_c t)`    |
| 1   |         180° | `-sin(2π f_c t)`   |

This is called **BPSK** (Binary Phase Shift Keying). Each bit lasts `1 / bit_rate` seconds. During that time, we send `sin` for a 0, or `-sin` for a 1.

![BPSK waveform](https://media.geeksforgeeks.org/wp-content/uploads/20230924143610/WhatsApp-Image-2023-08-29-at-125537-PM.webp)

We could also assign a phase offset to every 2 bits:

| Bits | Phase offset |
| ---- | -----------: |
| 00   |          45° |
| 01   |         135° |
| 11   |         225° |
| 10   |         315° |

This is called **QPSK** (Quadrature Phase Shift Keying).

- TODO: quiz me 10 questions

## Section 4 - How They Are Transmitted

- TODO: How are they generated? Different frequencies?

### 4 - 1 Seeing the Frequencies With an FFT

On a spectrum analyzer, we should see 3 frequencies for the AM signal above. We can also compute them with an FFT.

Say we sample at `f_s = 10000 Hz`, for `T = 0.2 s`. Then the number of samples is:

$$
N = f_s T = 10000 \cdot 0.2 = 2000
$$

And the bin size of the FFT is:

$$
\Delta f = \frac{f_s}{N} = \frac{1}{T} = 5 \text{ Hz}
$$

So on the FFT chart, we see 0 Hz, 5 Hz, 10 Hz, ..., up to 5000 Hz. This highest frequency is the **Nyquist frequency**, `f_s / 2`.

So two things limit what we can see:

- The **sampling frequency** sets the highest frequency.
- The **recording time** sets the bin size, which is how close together two frequencies can be.

For example, the 3 frequencies of our AM signal are only 2 Hz apart. With 5 Hz bins, we can't tell them apart, so we need to record for longer than `1 / 2 = 0.5 s`. With 1 s, the bins are 1 Hz, and we see all 3.

Similarly, if an IMU samples at 126 Hz, its Nyquist frequency is 63 Hz, so we can only recognize signals below 63 Hz. Faster ones don't just disappear: they show up as a wrong, lower frequency, which is called **aliasing**. And if we want a bin size of 0.1 Hz, we need to record for `1 / 0.1 = 10 s`.

## Section 5 - Bluetooth Uses a Much Smaller Bandwidth Than Wi-Fi

We know that a modulated signal can be decomposed into multiple frequencies around its carrier. So even with a single carrier, a signal always takes up some bandwidth.

**A frequency band is a range, with a low bound and a high bound.** For example, the 2.4 GHz band goes from 2400 MHz to 2483.5 MHz. It is divided into channels, which are smaller ranges:

| Name | What it is | Example |
| ---- | ---------- | ------- |
| Band | a range of frequencies | 2400 to 2483.5 MHz |
| Channel | a smaller range inside the band | Wi-Fi channel 4: 2417 to 2437 MHz |
| Subcarrier | one carrier frequency inside the channel | 2427.3125 MHz |

**Wi-Fi uses a wide channel, with many subcarriers.** A channel is typically 20 MHz wide or more. **Each subcarrier is a sine wave with its own carrier frequency,** and they are evenly spaced around the channel's center `f_center`:

$$
f_k = f_{center} + k \Delta f, \quad k = \pm 1, \pm 2, \ldots
$$

In Wi-Fi 4 and 5, the spacing `Δf` is 312.5 kHz. In Wi-Fi 6, it is 78.125 kHz.

Wi-Fi sends all subcarriers at the same time, and modulates each one separately, for example with the QPSK above. So each one carries a different part of the data. This is called **OFDM** (Orthogonal Frequency Division Multiplexing).

Their sidebands overlap, so why don't they disturb each other? Each symbol is held for `1 / Δf`, which is 3.2 μs for 312.5 kHz. In that time, any two subcarriers differ by a whole number of cycles, so when the receiver looks for one of them, all others average out to 0. That is what "orthogonal" means. It is also our FFT rule from 4 - 1: a recording time of `T` gives bins of `1 / T`, so each subcarrier falls exactly into its own bin.

**Bluetooth Low Energy (BLE) uses a narrow channel.** It is only 2 MHz wide, with a single carrier. BLE modulates it with **GFSK** (Gaussian Frequency Shift Keying), which is a form of FM: a 1 shifts the frequency up, and a 0 shifts it down. Before that, a Gaussian filter smooths the bits, so that the frequency doesn't jump, which keeps the bandwidth small.

Now assume that we receive Bluetooth and Wi-Fi signals together, with the noise `n(t)`:

$$
r(t) = r_{wifi}(t) + r_{ble}(t) + n(t)
$$

We would see a combined spectrum, where Wi-Fi is wide and flat, and BLE has a narrow peak at its own center frequency:

<div style="text-align: center;">
    <p align="center">
       <figure>
            <img src="/img/waves/wifi-and-bluetooth-spectra.png" style="max-width: 100%;" alt="A wide, flat Wi-Fi spectrum with a narrow Bluetooth LE peak inside"/>
       </figure>
    </p>
</div>

In the meantime, BLE uses **frequency hopping**: it keeps switching to another channel, so that the two don't interfere at the same frequency for too long.

### 5 - 1 Why Do BLE and Wi-Fi Choose Such Different Bandwidths?

They can share the same 2.4 GHz **band**, but the **bandwidth** of their channels is very different, because they are designed for different goals:

| Design consideration             | Wi-Fi                              | Bluetooth LE               |
| -------------------------------- | ---------------------------------- | -------------------------- |
| Primary objective                | High throughput                    | Low energy consumption     |
| Typical channel width or spacing | 20 MHz or more                     | 2 MHz                      |
| Modulation                       | OFDM with PSK/QAM                  | GFSK                       |
| Radio complexity                 | Higher                             | Lower                      |
| Typical power source             | Rechargeable battery or wall power | Can operate on a coin cell |

The most fundamental thing is: **the more bandwidth, the more bits per second.** The theoretical limit is given by the **Shannon-Hartley theorem**:

$$
C = B \log_2(1 + SNR)
$$

- `C` is the channel capacity, in bits/s.
- `B` is the bandwidth, in Hz.
- `SNR` is the signal power divided by the noise power. It is a plain ratio, not in dB.

For example, with an SNR of 100 (20 dB):

|    Bandwidth | Theoretical channel capacity |
| -----------: | ---------------------------: |
|        1 MHz |                    6.66 Mbps |
|        2 MHz |                   13.32 Mbps |
| 20 MHz (Wi-Fi) |                  133.16 Mbps |

However, this assumes that the SNR stays the same. A wider channel also lets in more noise, so to keep the SNR, we need to transmit with more power. With the same power, going from 1 MHz to 20 MHz lowers the SNR from 100 to 5, and the capacity is only 51.70 Mbps: about 8x as much, not 20x.

So Wi-Fi spends more bandwidth and power to get a high throughput. BLE only needs to send a little data, so a narrow channel and a simple radio are enough, and save energy.

### 5 - 2 PHY Rate and Wavelength

In wireless communication, the **PHY rate** is the physical layer data rate, in Mbps or Gbps. It is **the theoretical ceiling of communication** over a link, for example between a Wi-Fi client and an access point. The real throughput is lower, because headers, acknowledgments and waiting for a free channel take time too.

| Standard | Band | Maximum PHY rate |
| -------- | ---- | ---------------: |
| Wi-Fi 4 | 2.4 GHz and 5 GHz | 600 Mbps |
| Wi-Fi 5 | 5 GHz only | 6.9 Gbps |
| BLE 1M | 2.4 GHz | 1 Mbps |
| BLE 2M | 2.4 GHz | 2 Mbps |

BLE stands for Bluetooth Low Energy. BLE 2M came with Bluetooth 5, whose 5.x versions (2016 - 2023) are mainstream.

In both Wi-Fi and Bluetooth, a simple carrier wave is:

$$
y_c(t) = \sin(2\pi f t + \phi)
$$

For example, with `f = 2427 MHz`, which is in the 2.4 GHz band, the wavelength is:

$$
\lambda = \frac{c}{f} = \frac{3.0 \cdot 10^8 \text{ m/s}}{2.427 \cdot 10^9 \text{ Hz}} \approx 0.12 \text{ m}
$$

## Section 6 - How BLE Organizes Data: GATT

To organize, discover and exchange application data, BLE has a standard called **GATT (Generic Attribute Profile)**.

### 6 - 1 Characteristics and Services

E.g., imagine a robot has the following data:

| Name             | Value |
| ---------------- | ----: |
| Battery Level    |    85 |
| CPU Temperature  |    52 |
| Linear Velocity  |   0.2 |
| Angular Velocity |   0.1 |
| JPEG Quality     |    50 |

Each field can be exposed as a **characteristic** in GATT. Each characteristic has:

- **Properties**: Read, Write, Notify, etc.
- **Type**: what the characteristic represents, identified by a UUID (Universally Unique Identifier).
- **Value**: the actual data, as a sequence of bytes.

The data format (e.g., `uint8_t`, `float32`) is defined by the Bluetooth specification for standard characteristics, or by the application developer for custom ones.

When you have more characteristics, you can group them into **services**. A service is simply a group of related characteristics, and it also has a UUID. E.g.:

- **Battery Service**: battery level, battery voltage
- **Motion Service**: linear velocity, angular velocity
- **Camera Service**: JPEG quality, frame rate

A **GATT server** is the device that hosts the data, in our case the Raspberry Pi on the robot. A **GATT client** is the device that accesses it, in our case the iPhone.

### 6 - 2 Service Discovery and Characteristic Discovery

After the connection is established, the client asks what the server has (**service discovery** and **characteristic discovery**):

1. iPhone → robot: What services do you have?
2. iPhone ← robot: Battery, Motion, Camera.
3. iPhone → robot: What is inside the Battery Service?
4. iPhone ← robot: Battery level and voltage, with their UUIDs, properties and handles.

A **handle** is a 16-bit address of an entry on the server. After discovery, the client reads and writes by handle, so it doesn't have to send the 16-byte UUID every time.

### 6 - 3 Notify and Descriptors

If you want the server to stream data to the client instead of the client polling for it, you use **Notify**.

The server can attach extra information or configuration to a characteristic, called a **descriptor**. One particular descriptor is the **Client Characteristic Configuration Descriptor (CCCD)**. It is added when a characteristic supports Notify or Indicate. The server keeps a separate CCCD **value per client**, even though the characteristic has only one CCCD declaration.

E.g., the **Linear Velocity characteristic**:

- UUID: `a1000001-1234-4567-89ab-123456789abc` (a custom UUID)
- Value: 0.2 m/s
- Data format: `float32`, little-endian
- Properties: Read, Notify
- CCCD:
    - Laptop: disabled (`0x0000`)
    - iPhone: enabled (`0x0001`)

Here is how Notify and the CCCD work, in order:

1. **The server defines the characteristic** and the properties it supports. If it supports Notify or Indicate, the server creates a CCCD for it.
2. **The client discovers** the characteristic and its properties.
3. **The client subscribes** by writing `0x0001` to the CCCD (`0x0002` asks for Indicate, which the client must acknowledge).
4. **The server sends a notification** to each subscribed client whenever it has new data.
5. **The client unsubscribes** by writing `0x0000` to the CCCD.

### 6 - 4 Q&A

**1. Does GATT define message schemas?**

No. GATT defines how data is organized and accessed on the server. What the bytes mean is up to the Bluetooth specification for standard characteristics, or to us for custom ones.

**2. Does a CCCD exist even with only one client?**

Yes. It belongs to the characteristic, so it exists as soon as the characteristic supports Notify or Indicate, whether zero, one or many clients connect.

**3. Does a characteristic have to represent a single field?**

No. E.g., you could expose `/odom` as a single characteristic containing several fields: x, y, yaw, ...

Mumble goes all the way with this (`docs/ble_link.md`, `MUMB-18/3-phone-waypoints`, `7d760dc`). Instead of the Battery, Motion and Camera services above, it has **one service with three characteristics**, and packs its own messages into them:

| Characteristic | Access | Content                                     |
| -------------- | ------ | ------------------------------------------- |
| `info`         | read   | protocol version                            |
| `uplink`       | write  | login, joystick, commands, waypoint changes |
| `downlink`     | notify | everything the robot sends                  |

Each packet starts with a 4-byte header (message type, packet number, fragment index, fragment count), so one `downlink` characteristic carries the pose, lidar, map and route.
