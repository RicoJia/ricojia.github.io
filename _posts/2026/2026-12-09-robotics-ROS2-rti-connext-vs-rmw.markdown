---
layout: post
title: Robotics - [ROS2 Foundation] RTI Connext vs ROS 2 (rmw)
date: '2026-12-09 14:30'
subtitle: Participants, SPDP/SEDP Discovery, Native Connext Interop, Content Filtering, TypeObject, Parameter Endpoints
header-img: "img/post-bg-architecture-2.jpg"
tags:
    - Robotics
    - ROS2
comments: true
---

These are notes from an RTI talk, in the order a ROS 2 app runs: start up, discover, send data, then parameters and services. For the DDS basics, see [DDS Notes](https://ricojia.github.io/2024/11/13/robotics-ROS2-foundation-DDS/).

Links:

- Wireshark plotting for RTPS traffic: [rticonnextdds-wirechart](https://github.com/rticommunity/rticonnextdds-wirechart)
- Use cases (UMAA): [rticonnextdds-usecases-umaa](https://github.com/rticommunity/rticonnextdds-usecases-umaa)

## 0. First, Understand the Architecture

The RMW (ROS Middleware Interface) lets us switch the DDS implementation (RTI Connext, Cyclone DDS, Fast DDS) without changing application code:

```bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp   # or rmw_connextdds
```

<div style="text-align: center;">
<p align="center">
    <figure>
        <img src="/img/rti-connext/ros2-vs-pure-dds-stack.png" height="450" alt="ROS 2 stack (rclcpp, rcl, RMW, DDS) next to a pure DDS application calling Connext directly; both speak DDS-RTPS on the wire"/>
    </figure>
</p>
</div>

However, using Connext through RMW is different from using Connext directly. RMW exposes a **standardized subset** of the underlying middleware's features. Going directly to DDS gives us more control.

## 1. Start Up - Participants, Nodes and Endpoints

Imagine you have three ROS 2 processes on a robot:

- IMU driver
- SLAM
- Controller

Each process joins the DDS network as a **domain participant**. Under each participant, there are:

| DDS terminology   | ROS 2 equivalent              |
| ----------------- | ----------------------------- |
| Domain            | `ROS_DOMAIN_ID`               |
| DomainParticipant | Usually one per ROS 2 context |
| DataWriter        | Publisher endpoint            |
| DataReader        | Subscription endpoint         |
| Topic             | Named data channel            |
| Sample            | An individual message         |
| Locator           | Network address and port      |

<div style="text-align: center;">
<p align="center">
    <figure>
        <img src="/img/rti-connext/participants-and-endpoints.svg" height="350" alt="Three processes, each with one participant; the IMU writer on /imu matches the SLAM reader, the SLAM writer on /odom matches the controller reader"/>
    </figure>
</p>
</div>

So when you call

```cpp
rclcpp::init(argc, argv);
```

ROS 2 initializes its context and middleware. Depending on **the RMW implementation**, the actual DDS participant might be created lazily (e.g., when the first node is created). Since Foxy, ROS 2 creates **one participant per context instead of one per node**, so all nodes in the same context share one participant.

### Why Composable Nodes Help

Composable nodes loaded into one container share the container's context, so the whole container is just one DDS participant.

<div style="text-align: center;">
<p align="center">
    <figure>
        <img src="/img/rti-connext/composable-nodes-one-participant.png" height="250" alt="Separate processes give 3 participants; composable nodes in one container share 1 participant"/>
    </figure>
</p>
</div>

## 2. Discovery: How Do Publishers and Subscribers Find Each Other?

Unlike ROS 1, there is no central ROS master that introduces nodes to each other. DDS normally handles discovery in two stages.

### 2.1 SPDP - Participant Discovery (Simple Participant Discovery Protocol)

Participants announce themselves to other participants over UDP. By default this is multicast, and it can be configured to use unicast peer lists instead. After this stage, DDS knows who exists.

<div style="text-align: center;">
<p align="center">
    <figure>
        <img src="/img/rti-connext/spdp-discovery.svg" height="300" alt="Participants announcing themselves during SPDP"/>
    </figure>
</p>
</div>

### 2.2 SEDP - Endpoint Discovery (Simple Endpoint Discovery Protocol)

Now, participants advertise their DataWriters and DataReaders. A writer and a reader match when their topic, type and QoS are compatible. E.g.,

<div style="text-align: center;">
<p align="center">
    <figure>
        <img src="/img/rti-connext/sedp-endpoint-match.png" height="150" alt="IMU process writer on /imu and SLAM process reader on /imu match on topic, type and QoS"/>
    </figure>
</p>
</div>

After matching, DDS can start delivering IMU messages to SLAM. The important distinction is that **discovery traffic is separate from application data traffic**. **Even a publisher that never publishes a message creates discovery overhead.**

So in total, assume:

- `P` = number of participants
- `E` = number of endpoints per participant
- All participants discover all other participants

Each participant learns about `(P-1)E` remote endpoints, so the whole system stores `P(P-1)E` remote endpoint records.

Example: the fewer participants, the better. For 50 participants, each with 100 endpoints:

$$
\begin{gather*}
N_{\text{remote}} = 49 \times 100 = 4{,}900 \\
N_{\text{total}} = 50 \times 4{,}900 = 245{,}000
\end{gather*}
$$

If you consolidate the same 5,000 endpoints into five equally sized participants (1,000 endpoints each):

$$
\begin{gather*}
N_{\text{total}} = 5 \times 4 \times 1{,}000 = 20{,}000
\end{gather*}
$$

That is about 12.25 times fewer remote endpoint records, even though you have not removed any application endpoints.

## 3. A Pure Connext App Can Still Talk to ROS 2 Nodes

Imagine you implement a sensor driver without using `rclcpp` at all. It can still communicate with a ROS 2 SLAM node, because both speak the same wire protocol, **DDS-RTPS** (Real-Time Publish-Subscribe). This works even across DDS vendors, e.g., a Connext driver and a Cyclone DDS SLAM node.

<div style="text-align: center;">
<p align="center">
    <figure>
        <img src="/img/rti-connext/pure-connext-to-ros2.png" height="300" alt="A pure Connext DDS driver publishes rt/imu over DDS-RTPS to a ROS 2 SLAM node running on rclcpp, RMW and Cyclone DDS"/>
    </figure>
</p>
</div>

The catch is that ROS 2 renames topics and types when it maps them to DDS. The `rt/` prefix marks a ROS topic. A native Connext app needs **compatible topic names**, types, serialization, domain IDs and QoS.

| ROS 2                 | Underlying DDS                   |
| --------------------- | -------------------------------- |
| `/chatter`            | `rt/chatter`                     |
| `/imu`                | `rt/imu`                         |
| `std_msgs/msg/String` | `std_msgs::msg::dds_::String_`   |

The CPU architecture doesn't matter: x86 and ARM (like a Jetson) can exchange messages, because DDS serializes with a standard format (CDR) whose header carries an endianness flag.

## 4. Sending Actual Data

After discovery, the IMU driver can start publishing.

### 4.1 IDL - Interface Definition Language

IDL is **a description of the structure of the data**. It doesn't contain the actual data. You can define a message:

```
struct SensorReading {
    double range;
    double intensity;
    long sensor_id;
};
```

RTI's `rtiddsgen` generates language-specific code from that description:

```
IDL file --> rtiddsgen --> C++ data types
                       --> serialization code
                       --> DDS type support
```

### 4.2 Content Filtering

A DDS writer sends every sample to its matched readers, even if a reader is not interested in every individual sample. A content filter is an SQL-like expression on the message fields (e.g., `sensor_id = 4`). It can be applied on the reader side or on the writer side. Writer-side filtering saves bandwidth, because filtered-out samples never go on the wire. For example,

<div style="text-align: center;">
<p align="center">
    <figure>
        <img src="/img/rti-connext/reader-vs-writer-filtering.png" height="300" alt="Reader-side filtering sends all 6 samples and the reader drops 3; writer-side filtering sends only the 3 wanted samples"/>
    </figure>
</p>
</div>

### 4.3 TypeObject - How Wireshark Understands Your Data

Imagine Wireshark captures some binary data:

```
9a 99 99 99 99 99 09 40 ...
```

Without knowing the message structure, it cannot tell whether those bytes represent a distance, an intensity or something else. DDS can exchange a description of the data type, called a **TypeObject** (from the DDS-XTypes spec).

<div style="text-align: center;">
<p align="center">
    <figure>
        <img src="/img/rti-connext/typeobject-decoding.png" height="300" alt="Raw bytes plus the TypeObject (double range, double intensity, long sensor_id) decode to range 3.2 m, intensity 0.85, sensor_id 4"/>
    </figure>
</p>
</div>

The TypeObject can be included in discovery announcements or retrieved separately on demand, depending on the DDS version and configuration. Disabling type propagation reduces discovery overhead, but it can affect dynamic type inspection and type compatibility checking. Tools may still decode data if you provide the type definition separately.

### 4.4 Reliability over UDP

UDP **does not guarantee packet delivery**. DDS implements its own reliability on top of UDP: the writer sends periodic heartbeats, and the reader replies with which sequence numbers it is missing (RTPS `HEARTBEAT` / `ACKNACK`). Suppose SLAM sends five numbered messages, but the receiver misses message 3. The writer must retain old messages long enough to retransmit message 3.

RTI provides QoS (Quality of Service) policies for controlling:

- How many samples can be stored.
- How many unacknowledged samples can be outstanding (the send window).
- How frequently heartbeats are sent.
- How long a writer can block when its queue is full.

In Connext, the send window is separate from the history depth, although both affect reliability behavior.

Note that **RELIABLE does not mean guaranteed delivery regardless of network conditions.** If the network is disconnected long enough, samples **may be overwritten**, publishing may block, or writes may time out, depending on the QoS configuration. More on QoS in [ROS2 QoS](https://ricojia.github.io/2025/01/13/ROS2-QoS/).

## 5. ROS 2 Parameters: Why Are There So Many Endpoints?

This is one of the more interesting points in the RTI talk. When you create a seemingly empty ROS 2 node:

```cpp
auto node = std::make_shared<rclcpp::Node>("slam");
```

ROS 2 automatically provides six parameter services. Each service has a request topic and a response topic, so each node gets 12 topics, plus a publisher on `/parameter_events`.

| Service                     | Purpose                         |
| --------------------------- | ------------------------------- |
| `get_parameters`            | Read parameter values           |
| `set_parameters`            | Change values                   |
| `set_parameters_atomically` | Change values as one operation  |
| `list_parameters`           | List available parameters       |
| `describe_parameters`       | Read parameter descriptions     |
| `get_parameter_types`       | Read parameter types            |

For nodes that do not need remote parameter access, you can disable them:

```cpp
rclcpp::NodeOptions options;

options.start_parameter_services(false);

auto node = std::make_shared<rclcpp::Node>(
    "slam", options);
```

### 5.2 RTI's Proposed Design: One Keyed Topic

Instead of creating separate parameter topics for every node, imagine defining one global DDS topic:

```
/system_parameters
```

Each sample contains the node name, parameter name and parameter value.

| Node name  | Parameter name   | Value      |
| ---------- | ---------------- | ---------- |
| slam       | `voxel_size`     | 0.1        |
| slam       | `max_iterations` | 30         |
| controller | `max_velocity`   | 2.0        |
| imu_driver | `frame_id`       | `imu_link` |

The combination of node name and parameter name becomes the **key**. This is very similar to a composite primary key in a database. The value can be an IDL union, which lets a sample hold different types of values, such as integers, floating-point numbers or strings.

<div style="text-align: center;">
<p align="center">
    <figure>
        <img src="/img/rti-connext/keyed-parameter-topic.svg" height="300" alt="SLAM, controller and IMU driver each have one reader and one writer on a single keyed DDS topic; key = (node_name, parameter_name), value = typed parameter"/>
    </figure>
</p>
</div>

## 6. Services and Actions Are Built from Topics

### 6.1 Services

Suppose the controller calls a service to reset SLAM.

```cpp
client->async_send_request(request);
```

Underneath, DDS uses two topics: a request topic (`rq/<service>Request`) and a response topic (`rr/<service>Reply`). The client contains a request writer and a response reader. The server contains a request reader and a response writer. That's 4 endpoints for one client and one server.

### 6.2 Actions

An action is a service-like operation that can take a long time, provides progress updates and can be canceled. Underneath, a ROS 2 action consists of:

| Interface           | DDS topics |
| ------------------- | ---------- |
| Send goal service   | 2          |
| Cancel goal service | 2          |
| Get result service  | 2          |
| Feedback topic      | 1          |
| Status topic        | 1          |
| **Total**           | **8**      |
