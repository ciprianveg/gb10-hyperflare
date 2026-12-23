/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Ranks of one model on separate hosts: rendezvous at rank zero and connect their RoCE transport.

pub use flare_helios::execution::roce_fabric::{Links, Selection, Shape};
use std::sync::Arc;

/// How a rank's transport links to its peers: the shape, which links may carry rails, and this
/// host's device selection and queue-pair traffic class.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Routing {
    pub shape: Shape,
    pub links: Links,
    pub roce: Selection,
}

use flare_helios::{
    execution::{CollectiveHandle, RankStream},
    runtime_core::{ClusterRank, NativeModel},
    startup::StartupProgress,
};

type Failure = Box<dyn std::error::Error>;

const NO_TRANSPORT: &str = "this flare build has no RoCE transport for multi-host cores; on Linux x86_64, rebuild with --features roce";

/// Reject unsupported serving before loading resources or sizing caches.
pub fn require_transport() -> Result<(), Failure> {
    if cfg!(all(
        target_os = "linux",
        any(target_arch = "aarch64", feature = "roce")
    )) {
        Ok(())
    } else {
        Err(NO_TRANSPORT.into())
    }
}

#[cfg(all(target_os = "linux", any(target_arch = "aarch64", feature = "roce")))]
pub use flare_helios::execution::roce::RoceTransport;

#[cfg(not(all(target_os = "linux", any(target_arch = "aarch64", feature = "roce"))))]
pub struct RoceTransport;

#[cfg(all(target_os = "linux", any(target_arch = "aarch64", feature = "roce")))]
pub struct MultiRoceTransport {
    channels: Vec<(String, RoceTransport)>,
}

#[cfg(not(all(target_os = "linux", any(target_arch = "aarch64", feature = "roce"))))]
pub struct MultiRoceTransport;

#[cfg(all(target_os = "linux", any(target_arch = "aarch64", feature = "roce")))]
impl flare_helios::execution::CollectiveTransport for MultiRoceTransport {
    fn check_running(&self) -> flare_helios::Result<()> {
        for (id, channel) in &self.channels {
            flare_helios::execution::CollectiveTransport::check_running(channel)
                .map_err(|error| communicator_failure(id, "running check", error))?;
        }
        Ok(())
    }

    fn health(&self) -> flare_helios::Result<()> {
        for (id, channel) in &self.channels {
            flare_helios::execution::CollectiveTransport::health(channel)
                .map_err(|error| communicator_failure(id, "health check", error))?;
        }
        Ok(())
    }

    fn needs_rollover(&self) -> bool {
        self.channels.iter().any(|(_, channel)| {
            flare_helios::execution::CollectiveTransport::needs_rollover(channel)
        })
    }

    fn counters_regions(&self) -> Vec<(String, u64, usize)> {
        self.channels
            .iter()
            .filter_map(|(id, channel)| {
                flare_helios::execution::CollectiveTransport::counters_region(channel)
                    .map(|(address, nbytes)| (id.clone(), address, nbytes))
            })
            .collect()
    }

    fn pause_and_drain(&self) -> flare_helios::Result<()> {
        let mut first_error = None;
        for (id, channel) in &self.channels {
            if let Err(error) = flare_helios::execution::CollectiveTransport::pause_and_drain(channel)
            {
                first_error.get_or_insert_with(|| communicator_failure(id, "pause", error));
            }
        }
        first_error.map_or(Ok(()), Err)
    }

    fn reset_and_resume(&self) -> flare_helios::Result<()> {
        let mut first_error = None;
        for (id, channel) in &self.channels {
            if let Err(error) = flare_helios::execution::CollectiveTransport::reset_and_resume(channel)
            {
                first_error.get_or_insert_with(|| communicator_failure(id, "reset", error));
            }
        }
        first_error.map_or(Ok(()), Err)
    }
}

#[cfg(all(target_os = "linux", any(target_arch = "aarch64", feature = "roce")))]
fn communicator_failure(
    id: &str,
    operation: &str,
    error: flare_helios::Error,
) -> flare_helios::Error {
    flare_helios::ExecutionError::Poisoned(flare_helios::Failure::new(format!(
        "RoCE communicator {id} {operation} failed: {error}"
    )))
    .into()
}

/// A rank's connection to the rest of its cluster; the transport must outlive every replay.
pub struct Joined<S> {
    pub streams: S,
    pub transport: Arc<MultiRoceTransport>,
    /// A peer's host prefix record service, which rank zero drives until it closes its store.
    pub records: Option<flare_helios::offload::shard::Service>,
}

/// The collective transport handle bound to each rank's manifest for poll-time health checks and
/// coordinated between-frame sequence rollover.
pub fn collectives(transport: &Arc<MultiRoceTransport>) -> CollectiveHandle {
    #[cfg(all(target_os = "linux", any(target_arch = "aarch64", feature = "roce")))]
    {
        CollectiveHandle::new(transport.clone())
    }
    #[cfg(not(all(target_os = "linux", any(target_arch = "aarch64", feature = "roce"))))]
    {
        let _ = transport;
        unreachable!("no transport without RoCE support")
    }
}

#[cfg(all(target_os = "linux", any(target_arch = "aarch64", feature = "roce")))]
fn declarations(
    owner: &NativeModel,
) -> Result<Vec<flare_helios::runtime_core::roce_communicators::Declaration>, Failure> {
    use flare_helios::runtime_core::roce_communicators::{Declaration, require_cluster_transport};
    let comms = require_cluster_transport(owner.roce_communicators(0).filter(|v| !v.is_empty()))?;
    Ok(comms.iter().map(Declaration::from).collect())
}

#[cfg(all(target_os = "linux", any(target_arch = "aarch64", feature = "roce")))]
fn agree_communicators(
    records: &[Vec<u8>],
) -> Result<
    std::collections::BTreeMap<String, flare_helios::runtime_core::roce_communicators::Declaration>,
    Failure,
> {
    let records = records
        .iter()
        .map(|record| serde_json::from_slice(record))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(flare_helios::runtime_core::roce_communicators::agree(&records)?)
}

/// Open every normalized communicator over the fabric every rank discovered.
#[cfg(all(target_os = "linux", any(target_arch = "aarch64", feature = "roce")))]
fn open(
    owner: &NativeModel,
    fabric: &flare_helios::execution::roce_fabric::Fabric,
    endpoints: &[Vec<u8>],
    routing: &Routing,
) -> Result<MultiRoceTransport, Failure> {
    use flare_helios::execution::roce_fabric;
    use flare_helios::runtime_core::roce_communicators::require_cluster_transport;

    let comms = require_cluster_transport(owner.roce_communicators(0).filter(|v| !v.is_empty()))?;
    let mut channels = Vec::new();
    for comm in comms {
        let selected = comm
            .members
            .iter()
            .map(|&rank| {
                let bytes = endpoints.get(rank).ok_or("communicator endpoint missing")?;
                Ok(roce_fabric::decode(bytes)?)
            })
            .collect::<Result<Vec<_>, Failure>>()?;
        let topology = fabric.topology(
            &selected,
            comm.transport.rank,
            routing.shape,
            routing.links,
        )?;
        // SAFETY: Signed disjoint storage is restored and owner outlives every transport.
        // No model graph runs until all communicators on every rank have connected.
        channels.push((
            comm.id.clone(),
            unsafe { RoceTransport::open(&comm.transport, &topology)? },
        ));
    }
    Ok(MultiRoceTransport { channels })
}

#[cfg(all(target_os = "linux", any(target_arch = "aarch64", feature = "roce")))]
fn local_records(transport: &MultiRoceTransport) -> Result<Vec<u8>, Failure> {
    use flare_helios::runtime_core::roce_communicators::Connection;
    let mut records = Vec::new();
    for (id, channel) in &transport.channels {
        records.push(Connection {
            id: id.clone(),
            local_rank: channel.spec().rank,
            bytes: channel.local_record()?,
        });
    }
    Ok(serde_json::to_vec(&records)?)
}

#[cfg(all(target_os = "linux", any(target_arch = "aarch64", feature = "roce")))]
fn connect_all(
    transport: &mut MultiRoceTransport,
    catalog: &std::collections::BTreeMap<
        String,
        flare_helios::runtime_core::roce_communicators::Declaration,
    >,
    records: &[Vec<u8>],
) -> Result<(), Failure> {
    let records = records
        .iter()
        .map(|record| serde_json::from_slice(record))
        .collect::<Result<Vec<_>, _>>()?;
    let routed = flare_helios::runtime_core::roce_communicators::connection_records(catalog, &records)?;
    for (id, channel) in &mut transport.channels {
        channel.connect(routed.get(id).ok_or("communicator connection records missing")?)?;
    }
    Ok(())
}

#[cfg(all(target_os = "linux", any(target_arch = "aarch64", feature = "roce")))]
fn connected(transport: &RoceTransport) -> String {
    let topology = transport.topology();
    format!(
        "{} rails per {}{}{}: {}",
        topology.rails,
        match topology.shape {
            Shape::Mesh => "peer",
            Shape::Ring => "neighbor (experimental CPU relay ring)",
            Shape::Chain => "neighbor (experimental CPU relay chain)",
            Shape::HairpinRing => "peer (experimental hardware-hairpin ring)",
            Shape::HairpinChain => "peer (experimental hardware-hairpin chain)",
        },
        match topology.links {
            Links::All => "",
            Links::Shared => ", switch only",
        },
        match topology.traffic_class {
            0 => String::new(),
            class => format!(", traffic class {class}"),
        },
        topology.peer_routes().join("; ")
    )
}

/// The transport shape a rank was started with, the links it may route over, and the traffic class
/// its queue pairs use, as the ranks exchange them before planning routes: `mesh`, `ring`,
/// `chain`, `hairpin-ring`, or `hairpin-chain`, followed by ` switch-only` when direct cables are
/// excluded and by ` traffic-class N` when the class is not zero. A record without a nonzero class
/// is the one builds without a traffic class setting send.
#[cfg(all(target_os = "linux", any(target_arch = "aarch64", feature = "roce")))]
fn shape_record(routing: &Routing) -> Vec<u8> {
    let links = match routing.links {
        Links::All => "",
        Links::Shared => " switch-only",
    };
    let class = match routing.roce.traffic_class {
        0 => String::new(),
        class => format!(" traffic-class {class}"),
    };
    format!("{}{links}{class}", routing.shape.name()).into_bytes()
}

/// Every rank must select the same shape, links and traffic class: a chain rank plans no route to
/// the far end that a ring rank would wait for, a switch-only rank routes a cabled partner over the
/// switch while the partner would wait on the cable, and a queue pair's traffic class sets the
/// switch priority of the packets it sends, so ranks with different classes would send one
/// direction of each link losslessly and the other best effort.
#[cfg(all(target_os = "linux", any(target_arch = "aarch64", feature = "roce")))]
fn agree_shape(records: &[Vec<u8>], routing: &Routing) -> Result<(), Failure> {
    let local = shape_record(routing);
    if let Some(rank) = records.iter().position(|record| *record != local) {
        return Err(format!(
            "rank {rank} selected RoCE transport shape {} where this rank selected {}",
            String::from_utf8_lossy(&records[rank]),
            String::from_utf8_lossy(&local)
        )
        .into());
    }
    Ok(())
}

/// A rank's admitted connections to the rest of its cluster, made before it loads.
pub enum Membership {
    /// Rank zero's connection to each peer, ranks 1 onward.
    Zero(Vec<RankStream>),
    /// A peer's connection to rank zero.
    Peer(RankStream),
}

impl flare_helios::runtime_core::CacheAgreement for Membership {
    fn caches(&mut self, local: (u64, u64)) -> flare_helios::Result<(u64, u64)> {
        use flare_helios::execution::rendezvous;
        match self {
            Membership::Zero(peers) => rendezvous::agree_capacity(peers, local),
            Membership::Peer(stream) => rendezvous::propose_capacity(stream, local),
        }
    }

    fn device_pools(&mut self, local: &[u64]) -> flare_helios::Result<Vec<u64>> {
        use flare_helios::execution::rendezvous;
        match self {
            Membership::Zero(peers) => rendezvous::agree_device_pools(peers, local),
            Membership::Peer(stream) => rendezvous::propose_device_pools(stream, local),
        }
    }

    fn device_pages(&mut self, local_device: u64) -> flare_helios::Result<u64> {
        use flare_helios::execution::rendezvous;
        match self {
            Membership::Zero(peers) => rendezvous::agree_device_pages(peers, local_device),
            Membership::Peer(stream) => rendezvous::propose_device_pages(stream, local_device),
        }
    }

    fn pool(
        &mut self,
        offer: flare_helios::offload::shard::PoolOffer,
    ) -> flare_helios::Result<Option<flare_helios::offload::shard::PoolPeers>> {
        use flare_helios::offload::shard;
        match self {
            Membership::Zero(peers) => Ok(shard::pool_rank_zero(offer, peers)?),
            Membership::Peer(stream) => Ok(shard::pool_peer(offer, stream)?),
        }
    }

    fn pool_approved(&mut self, approved: bool, world: usize) -> flare_helios::Result<bool> {
        self.all_ranks_accept(approved, world)
    }

    fn all_ranks_accept(&mut self, approved: bool, world: usize) -> flare_helios::Result<bool> {
        use flare_helios::execution::rendezvous;
        let records = match self {
            Membership::Zero(peers) => rendezvous::share_records(peers, vec![approved as u8])?,
            Membership::Peer(stream) => {
                rendezvous::exchange_record(stream, &[approved as u8], world)?
            }
        };
        Ok(records.iter().all(|record| record.as_slice() == [1]))
    }
}

/// Rank zero: exchange transport records with every admitted peer and wait until every rank's
/// transport is connected.
pub fn rank_zero(
    owner: &NativeModel,
    streams: Vec<RankStream>,
    progress: &StartupProgress,
    routing: Routing,
) -> Result<Joined<Vec<RankStream>>, Failure> {
    #[cfg(all(target_os = "linux", any(target_arch = "aarch64", feature = "roce")))]
    {
        use flare_helios::execution::{rendezvous, roce_fabric};
        let mut streams = streams;

        let phase = progress.phase("Connect RoCE transport", None);
        // Every rank learns every rank's devices and the shape, then plans the same routes from them.
        let fabric = roce_fabric::discover(&routing.roce)?;
        let shapes = rendezvous::share_records(&mut streams, shape_record(&routing))?;
        agree_shape(&shapes, &routing)?;
        let declared = rendezvous::share_records(
            &mut streams,
            serde_json::to_vec(&declarations(owner)?)?,
        )?;
        let catalog = agree_communicators(&declared)?;
        let endpoints =
            rendezvous::share_records(&mut streams, roce_fabric::encode(&fabric.endpoints))?;
        let mut transport = open(owner, &fabric, &endpoints, &routing)?;
        let records = rendezvous::share_records(&mut streams, local_records(&transport)?)?;
        connect_all(&mut transport, &catalog, &records)?;
        rendezvous::await_connected(&mut streams)?;
        phase.finish(
            transport
                .channels
                .iter()
                .map(|(id, channel)| format!("{id}: {}", connected(channel)))
                .collect::<Vec<_>>()
                .join("; "),
        );
        let phase = progress.phase("Join host prefix stores", None);
        match flare_helios::offload::shard::join_rank_zero(owner.offload(), &mut streams)? {
            Some(summary) => phase.finish(summary),
            None => phase.finish("none"),
        }
        Ok(Joined {
            streams,
            transport: Arc::new(transport),
            records: None,
        })
    }
    #[cfg(not(all(target_os = "linux", any(target_arch = "aarch64", feature = "roce"))))]
    {
        let _ = (owner, streams, progress, routing);
        Err(NO_TRANSPORT.into())
    }
}

/// A peer rank: exchange transport records with rank zero over its admitted stream, and connect.
pub fn peer(
    owner: &NativeModel,
    cluster: &ClusterRank,
    stream: RankStream,
    progress: &StartupProgress,
    routing: Routing,
) -> Result<Joined<RankStream>, Failure> {
    #[cfg(all(target_os = "linux", any(target_arch = "aarch64", feature = "roce")))]
    {
        use flare_helios::execution::{rendezvous, roce_fabric};
        let mut stream = stream;

        let phase = progress.phase("Connect RoCE transport", None);
        let fabric = roce_fabric::discover(&routing.roce)?;
        let shapes =
            rendezvous::exchange_record(&mut stream, &shape_record(&routing), cluster.world)?;
        agree_shape(&shapes, &routing)?;
        let declared = rendezvous::exchange_record(
            &mut stream,
            &serde_json::to_vec(&declarations(owner)?)?,
            cluster.world,
        )?;
        let catalog = agree_communicators(&declared)?;
        let endpoints = rendezvous::exchange_record(
            &mut stream,
            &roce_fabric::encode(&fabric.endpoints),
            cluster.world,
        )?;
        let mut transport = open(owner, &fabric, &endpoints, &routing)?;
        let records =
            rendezvous::exchange_record(&mut stream, &local_records(&transport)?, cluster.world)?;
        connect_all(&mut transport, &catalog, &records)?;
        rendezvous::report_connected(&mut stream)?;
        phase.finish(
            transport
                .channels
                .iter()
                .map(|(id, channel)| format!("{id}: {}", connected(channel)))
                .collect::<Vec<_>>()
                .join("; "),
        );
        let phase = progress.phase("Join host prefix stores", None);
        let records = flare_helios::offload::shard::join_peer_with_codecs(
            owner.offload(),
            owner.gpu_codec_cubins().to_vec(),
            owner.copy_gate(),
            Some(&owner.gpu_codecs()),
            &mut stream,
            cluster.rank,
            cluster.world,
        )?;
        phase.finish(match &records {
            Some(service) => service.summary.clone(),
            None => "none".to_owned(),
        });
        Ok(Joined {
            streams: stream,
            transport: Arc::new(transport),
            records,
        })
    }
    #[cfg(not(all(target_os = "linux", any(target_arch = "aarch64", feature = "roce"))))]
    {
        let _ = (owner, cluster, stream, progress, routing);
        Err(NO_TRANSPORT.into())
    }
}

#[cfg(test)]
mod pool_tests {
    use super::*;
    use flare_helios::runtime_core::CacheAgreement;
    use std::net::{TcpListener, TcpStream};

    #[test]
    fn pool_approval_is_unanimous_and_waits_for_every_rank() {
        for peer_approved in [true, false] {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let peer = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
            let zero = listener.accept().unwrap().0;
            let (ready, started) = std::sync::mpsc::channel();
            let zero = std::thread::spawn(move || {
                let approved = Membership::Zero(vec![RankStream::Tcp(zero)])
                    .pool_approved(true, 2)
                    .unwrap();
                ready.send(approved).unwrap();
                approved
            });
            assert!(
                started
                    .recv_timeout(std::time::Duration::from_millis(50))
                    .is_err()
            );
            let approved = Membership::Peer(RankStream::Tcp(peer))
                .pool_approved(peer_approved, 2)
                .unwrap();
            assert_eq!(approved, peer_approved);
            assert_eq!(started.recv().unwrap(), peer_approved);
            assert_eq!(zero.join().unwrap(), peer_approved);
        }
    }

    #[test]
    fn concurrency_selection_obeys_the_tightest_host() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let peer = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let zero = listener.accept().unwrap().0;
        let select = |mut member: Membership, limit: usize| {
            (1..=8)
                .rev()
                .find(|&slots| member.all_ranks_accept(slots <= limit, 2).unwrap())
                .unwrap()
        };
        let zero =
            std::thread::spawn(move || select(Membership::Zero(vec![RankStream::Tcp(zero)]), 6));
        assert_eq!(select(Membership::Peer(RankStream::Tcp(peer)), 3), 3);
        assert_eq!(zero.join().unwrap(), 3);
    }

    #[test]
    fn device_pools_agreement_exchanges_cluster_minimum() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let peer = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let zero = listener.accept().unwrap().0;
        let zero_handle = std::thread::spawn(move || {
            Membership::Zero(vec![RankStream::Tcp(zero)])
                .device_pools(&[80 << 30, 16 << 30])
                .unwrap()
        });
        let peer_agreed = Membership::Peer(RankStream::Tcp(peer))
            .device_pools(&[64 << 30, 24 << 30])
            .unwrap();
        let expected = vec![64 << 30, 16 << 30];
        assert_eq!(peer_agreed, expected);
        assert_eq!(zero_handle.join().unwrap(), expected);
    }
}

#[cfg(all(
    test,
    target_os = "linux",
    any(target_arch = "aarch64", feature = "roce")
))]
mod communicator_tests {
    use super::*;
    use flare_helios::runtime_core::{
        RoceSpec,
        roce_communicators::{Declaration, RoceCommunicator},
    };

    #[test]
    fn production_declaration_decoder_accepts_matching_records_and_rejects_missing_members() {
        let records = (0..2)
            .map(|rank| {
                let comm = RoceCommunicator {
                    id: "tp".into(),
                    members: vec![0, 1],
                    transport: RoceSpec {
                        proxy_abi: 14,
                        world: 2,
                        rank,
                        region_address: 0x10000,
                        region_bytes: 8192,
                        counters_address: 0x14000,
                        counters_bytes: 4096,
                        slot_bytes: 16,
                        pipe_bytes: 16,
                        varlen_bytes: 0,
                        ctrl_offset: 4096,
                        requires_closed_ring_proxy: false,
                    },
                };
                serde_json::to_vec(&vec![Declaration::from(&comm)]).unwrap()
            })
            .collect::<Vec<_>>();
        let catalog = agree_communicators(&records).unwrap();
        assert_eq!(catalog["tp"].members, vec![0, 1]);
        let mut missing = records.clone();
        missing[1] = b"[]".to_vec();
        assert!(agree_communicators(&missing).is_err());
        let mut malformed = records;
        malformed[0] = b"not json".to_vec();
        assert!(agree_communicators(&malformed).is_err());
    }
}

#[cfg(all(
    test,
    target_os = "linux",
    any(target_arch = "aarch64", feature = "roce")
))]
mod routing_tests {
    use super::*;

    #[test]
    fn ranks_agree_on_switch_only_links_and_mesh_keeps_its_record() {
        let mesh = Routing {
            shape: Shape::Mesh,
            links: Links::All,
            roce: Selection::default(),
        };
        let switched = Routing {
            links: Links::Shared,
            ..mesh.clone()
        };
        assert_eq!(shape_record(&mesh), b"mesh");
        assert_eq!(shape_record(&switched), b"mesh switch-only");
        let hairpin = Routing {
            shape: Shape::HairpinRing,
            ..mesh.clone()
        };
        assert_eq!(shape_record(&hairpin), b"hairpin-ring");
        assert!(agree_shape(&vec![shape_record(&hairpin); 4], &hairpin).is_ok());
        assert!(agree_shape(&[shape_record(&hairpin), shape_record(&mesh)], &hairpin).is_err());
        assert!(agree_shape(&vec![shape_record(&switched); 2], &switched).is_ok());
        let error = agree_shape(&[shape_record(&mesh), shape_record(&switched)], &mesh)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("rank 1 selected RoCE transport shape mesh switch-only where this rank selected mesh"),
            "{error}"
        );
    }

    #[test]
    fn ranks_agree_on_the_traffic_class_and_ignore_device_names() {
        let lossless = Routing {
            shape: Shape::Ring,
            links: Links::Shared,
            roce: Selection {
                devices: vec!["rocep1s0f1".into(), "roceP2p1s0f1".into()],
                traffic_class: 106,
            },
        };
        assert_eq!(shape_record(&lossless), b"ring switch-only traffic-class 106");
        // Hosts name their devices differently; only the class must match.
        let other_host = Routing {
            roce: Selection {
                devices: vec!["mlx5_1".into()],
                traffic_class: 106,
            },
            ..lossless.clone()
        };
        assert!(agree_shape(&[shape_record(&other_host), shape_record(&lossless)], &lossless).is_ok());
        let best_effort = Routing {
            roce: Selection::default(),
            ..lossless.clone()
        };
        assert_eq!(shape_record(&best_effort), b"ring switch-only");
        let error = agree_shape(&[shape_record(&lossless), shape_record(&best_effort)], &lossless)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("rank 1 selected RoCE transport shape ring switch-only where this rank selected ring switch-only traffic-class 106"),
            "{error}"
        );
    }
}

#[cfg(all(
    test,
    not(all(target_os = "linux", any(target_arch = "aarch64", feature = "roce")))
))]
mod transport_tests {
    use super::*;

    #[test]
    fn unsupported_build_rejects_multi_host_serving() {
        assert!(
            require_transport()
                .unwrap_err()
                .to_string()
                .contains("--features roce")
        );
    }
}
