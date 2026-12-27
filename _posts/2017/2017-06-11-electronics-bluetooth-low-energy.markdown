---
layout: post
title: "Electronics - Bluetooth Low Energy: GAP, GATT and BlueZ"
subtitle: Advertising, BLE Roles, Characteristics, Services, Notify, CCCD, bluetoothd, D-Bus
date: '2017-06-11 13:19'
header-img: "img/bg-material.jpg"
tags:
    - Electronics
---

[The radio side of BLE](/2017/06/09/electronics-modulation-wifi-bluetooth/) is about how bits get onto the 2.4 GHz band. This post is about what BLE does with them, in the order a phone meets a robot:

1. **GAP**: the robot announces itself, and the phone connects.
2. **GATT**: the phone finds out what data the robot has, and reads, writes or subscribes to it.
3. **BlueZ**: how a Linux program (our Raspberry Pi robot, Mumble) does both.

---

## Section 1 - GAP: Finding And Connecting

**GAP (Generic Access Profile)** handles device discovery, connection management and security.

**1. The peripheral advertises itself periodically.** It says something like "My name is [DEVICE_NAME], I provide services [UUID 1, UUID 2, ...], robot model info [manufacturer-specific data], and flags [discovery info]." All these fields are optional, and they must fit in a small advertising packet (31 bytes of data in legacy advertising), so a device picks what matters most.

**2. GAP defines four BLE roles:**

| Role            | What it does                              | Example                  |
| --------------- | ----------------------------------------- | ------------------------ |
| **Broadcaster** | Broadcasts connectionless data            | A temperature beacon     |
| **Observer**    | Receives connectionless data              | A beacon scanner         |
| **Peripheral**  | Advertises and accepts connections        | Mumble                   |
| **Central**     | Scans and initiates connections           | The iPhone               |

In our case the peripheral (Mumble) is also the GATT **server**, and the central (the iPhone) is also the GATT **client**. But GAP roles and GATT roles are independent: GAP is about who connects to whom, GATT is about who holds the data. A peripheral could just as well be a GATT client.

---

## Section 2 - GATT: Organizing The Data

To organize, discover and exchange application data, BLE has a standard called **GATT (Generic Attribute Profile)**.

### 2 - 1 Characteristics and Services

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

### 2 - 2 Service Discovery and Characteristic Discovery

After the connection is established (Section 1), the client asks what the server has (**service discovery** and **characteristic discovery**):

1. iPhone → robot: What services do you have?
2. iPhone ← robot: Battery, Motion, Camera.
3. iPhone → robot: What is inside the Battery Service?
4. iPhone ← robot: Battery level and voltage, with their UUIDs, properties and handles.

A **handle** is a 16-bit address of an entry on the server. After discovery, the client reads and writes by handle, so it doesn't have to send the 16-byte UUID every time.

### 2 - 3 Notify and Descriptors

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

### 2 - 4 Q&A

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

---

## Section 3 - BlueZ: BLE On Linux

**BlueZ** is the official Linux Bluetooth software stack. Together with the Linux kernel's Bluetooth subsystem, it handles GAP, GATT and other Bluetooth operations:

- **GAP:** advertising, scanning, establishing connections, pairing
- **GATT:** services, characteristics, notifications
- **ATT packet processing:** ATT (Attribute Protocol) is the packet format underneath GATT

### 3 - 1 bluetoothd

`bluetoothd` is the BlueZ background daemon, and it typically starts at boot. You can check its status with:

```bash
systemctl status bluetooth
```

It talks, through the Linux kernel, to the Pi's **Bluetooth controller** using **HCI (Host Controller Interface)**. The controller is hardware plus firmware that handles the lower-level work: sending and receiving packets, frequency hopping and radio timing.

<div style="text-align: center;">
    <p align="center">
       <figure>
            <img src="/img/bluetooth/ble-linux-stack.svg" height="520" alt="The BLE stack on Linux: custom application, D-Bus, bluetoothd, kernel Bluetooth subsystem, HCI, Bluetooth controller, radio waves"/>
       </figure>
    </p>
</div>

### 3 - 2 D-Bus

Our application is a separate program, so it needs a way to talk to `bluetoothd`. That's **D-Bus**, an **inter-process communication (IPC)** mechanism commonly used on Linux. It supports method calls, signals and properties.

E.g., we can make these calls (pseudocode):

```
gatt_manager.RegisterApplication(my_gatt_app_path, {})
advertising_manager.RegisterAdvertisement(my_advertisement_path, {})
```

BlueZ defines these D-Bus interfaces:

| D-Bus interface                   | Purpose                          |
| --------------------------------- | -------------------------------- |
| `org.bluez.Adapter1`              | Manage the Bluetooth adapter     |
| `org.bluez.Device1`               | Manage remote devices            |
| `org.bluez.GattManager1`          | Register GATT applications       |
| `org.bluez.GattService1`          | Represent a GATT service         |
| `org.bluez.GattCharacteristic1`   | Represent a characteristic       |
| `org.bluez.GattDescriptor1`       | Represent a descriptor           |
| `org.bluez.LEAdvertisingManager1` | Register BLE advertisements      |
| `org.bluez.LEAdvertisement1`      | Represent BLE advertising data   |

The direction is the surprising part: BlueZ lets an external application **expose** GATT services and advertisements. So our application doesn't only call BlueZ. It implements the D-Bus objects for its services, characteristics, descriptors and advertisement, and registers them with `bluetoothd` through the manager interfaces. When a phone reads a characteristic, `bluetoothd` calls back into our object over D-Bus.

