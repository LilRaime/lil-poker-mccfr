use std::collections::HashMap;

use lil_poker_mccfr::sim::{
    LbrConfig, ReplayAuditOpts, replay_match_log_str, replay_match_log_str_with_ev_audit,
    run_holdem_lbr_benchmark_preloaded,
};

#[test]
fn test_replay_match_log_str_parses_streets_and_showdowns() {
    let sample_log = "\
[MATCH_START] id=test-replay seat=0 blinds=50/100 stack=10000 players=2 seats=[s0:Hero,s1:Villain]
[GAME] h=1 s=preflop pos=SB hole=4d2s board=- pot=150 call=50 stack=9950 bb=100 b=167 src=bp raw=[3,5,14,48,29,0] act=fold guards=[\"PF_DISCIPLINE_GUARD\"] opp=UNK(50/25) ms=1
[HAND] h=1 board=- pot=100 win=[s1:+150]
[OPP] h=2 s=preflop seat=1 act=raise(215) pot=315
[GAME] h=2 s=preflop pos=BB hole=AcKc board=- pot=315 call=115 stack=9850 bb=100 b=13 src=bp raw=[0,10,20,30,40,0] act=raise(550) guards=[] opp=UNK(100/100) ms=1
[OPP] h=2 s=preflop seat=1 act=call(335) pot=1100
[GAME] h=2 s=flop pos=BB hole=AcKc board=Ah7s2c pot=1100 call=0 stack=9350 bb=100 b=50 src=bp raw=[0,10,30,60,0,0] act=raise(550) guards=[] opp=UNK(100/100) ms=1
[OPP] h=2 s=flop seat=1 act=raise(1650) pot=3300
[GAME] h=2 s=flop pos=BB hole=AcKc board=Ah7s2c pot=3300 call=1100 stack=8800 bb=100 b=50 src=subgame dec=guard raw=[0,80,10,10,0,0] act=call guards=[] opp=UNK(100/100) ms=12
[HAND] h=2 board=Ah7s2cTd3h pot=4400 win=[s0:+4400] sd=[s0:AcKc(Pair),s1:QdJd(High Card)]
";
    let strategy_map: HashMap<String, Vec<f64>> = HashMap::new();
    let summary = replay_match_log_str(
        "synthetic.log",
        sample_log,
        &strategy_map,
        None,
        false,
        0.70,
        2026,
    );
    assert_eq!(summary.files, 1);
    assert_eq!(summary.hands, 2);
    assert_eq!(summary.total_spots, 4);
    assert_eq!(summary.per_street_total, [2, 2, 0, 0]);
}

#[test]
fn test_lbr_benchmark_deterministic_smoke() {
    let cfg = LbrConfig {
        deals: 4,
        mc_rollouts: 16,
        seed: Some(42),
        quiet: true,
        ..Default::default()
    };
    let res1 = run_holdem_lbr_benchmark_preloaded::<HashMap<String, Vec<f64>>>(&cfg, None, None);
    let res2 = run_holdem_lbr_benchmark_preloaded::<HashMap<String, Vec<f64>>>(&cfg, None, None);

    assert_eq!(res1.total_deals, 4);
    assert_eq!(res1.total_hands, 8);
    assert!(res1.exploitability_mbb.is_finite() && res1.se_mbb.is_finite());
    assert_eq!(
        res1.exploitability_mbb.to_bits(),
        res2.exploitability_mbb.to_bits()
    );
    assert_eq!(res1.lbr_sb_mbb.to_bits(), res2.lbr_sb_mbb.to_bits());
    assert_eq!(res1.lbr_bb_mbb.to_bits(), res2.lbr_bb_mbb.to_bits());
}

#[test]
fn test_replay_ev_leak_analyzer_flags_postflop_mistake() {
    /* Folding quad Aces on the river facing a value bet is an unambiguous high-EV-loss leak */
    let leak_log = "\
[MATCH_START] id=test-ev-leak seat=0 blinds=50/100 stack=10000 players=2 seats=[s0:Hero,s1:Villain]
[OPP] h=1 s=preflop seat=1 act=raise(300) pot=400
[GAME] h=1 s=preflop pos=SB hole=AcAs board=- pot=400 call=200 stack=9800 bb=100 b=0 src=bp raw=[0,80,20,0,0,0] act=call(200) guards=[] opp=UNK(50/25) ms=1
[OPP] h=1 s=river seat=1 act=raise(1000) pot=2000
[GAME] h=1 s=river pos=SB hole=AcAs board=AhAdKc7h2s pot=2000 call=1000 stack=8800 bb=100 b=87 src=bp raw=[100,0,0,0,0,0] act=fold guards=[] opp=UNK(50/25) ms=1
[HAND] h=1 board=AhAdKc7h2s pot=3000 win=[s1:+3000]
";
    let strategy_map: HashMap<String, Vec<f64>> = HashMap::new();
    let summary = replay_match_log_str_with_ev_audit(
        "synthetic_leak.log",
        leak_log,
        &strategy_map,
        None,
        ReplayAuditOpts {
            enable_subgame: false,
            audit_ev_leaks: true,
            exploit_factor: 1.0,
            seed: 7,
            ..Default::default()
        },
    );
    assert!(
        summary.audited_postflop_spots >= 1,
        "River decision spot must be audited, got {}",
        summary.audited_postflop_spots
    );
    assert!(
        !summary.ev_leaks.is_empty(),
        "Folding quad Aces facing a river bet must trigger an EV leak"
    );
    assert!(
        summary.total_ev_loss_bb > 5.0,
        "Expected EV loss > 5.0 BB when folding the nuts, got {:.2}",
        summary.total_ev_loss_bb
    );
    assert_eq!(summary.ev_leaks[0].logged_action, "fold");
    assert_ne!(summary.ev_leaks[0].best_action, "fold");
    assert!(
        summary.new_total_ev_loss_bb.is_finite() && summary.new_total_ev_loss_bb >= 0.0,
        "new_total_ev_loss_bb must be recorded cleanly, got {}",
        summary.new_total_ev_loss_bb
    );
}

#[test]
fn test_replay_normalizes_uncallable_shove_and_records_src_dec() {
    let uncallable_log = "\
[MATCH_START] id=test-uncallable seat=0 blinds=100/200 stack=10000 players=2 seats=[s0:Hero,s1:Villain]
[GAME] h=1 s=preflop pos=SB hole=4s8c board=- pot=300 call=100 stack=4061 bb=200 b=151 src=pfhu dec=pfhu raw=[0,100,0,0,0,0,0,0] act=call guards=[] opp=UNK(50/25) ms=0
[OPP] h=1 s=preflop seat=1 act=check pot=400
[OPP] h=1 s=flop seat=1 act=raise(239) pot=639
[GAME] h=1 s=flop pos=SB hole=4s8c board=7sAd4c pot=639 call=239 stack=3961 bb=200 b=30 src=bp dec=bp raw=[0,92,7,0,0,1,0,0] act=call guards=[] opp=UNK(50/25) ms=0
[OPP] h=1 s=turn seat=1 act=raise(357) pot=1235
[GAME] h=1 s=turn pos=SB hole=4s8c board=7sAd4c8h pot=1235 call=357 stack=3722 bb=200 b=59 src=subgame dec=subgame raw=[0,20,74,3,4,0,0,0] act=call guards=[] opp=UNK(50/25) ms=10
[OPP] h=1 s=river seat=1 act=raise(15043) pot=16635
[GAME] h=1 s=river pos=SB hole=4s8c board=7sAd4c8hKc pot=16635 call=15043 stack=3365 bb=200 b=58 src=subgame dec=guard raw=[0,100,0,0,0,0,0,0] act=call guards=[] opp=UNK(50/25) ms=3
[HAND] h=1 board=7sAd4c8hKc pot=8322 win=[s1:+8322]
";
    let strategy_map: HashMap<String, Vec<f64>> = HashMap::new();
    let summary = replay_match_log_str_with_ev_audit(
        "synthetic_uncallable.log",
        uncallable_log,
        &strategy_map,
        None,
        ReplayAuditOpts {
            enable_subgame: true,
            audit_ev_leaks: true,
            exploit_factor: 0.0,
            seed: 42,
            ..Default::default()
        },
    );
    let max_ev_loss = summary
        .ev_leaks
        .iter()
        .map(|l| l.ev_loss_bb)
        .fold(0.0f64, f64::max);
    assert!(
        max_ev_loss < 10.0,
        "Uncallable river shove must normalize pot/call to hero stack (max_ev_loss={max_ev_loss:.2} BB, leaks={:?})",
        summary.ev_leaks
    );
    if let Some(river_diff) = summary
        .diffs
        .iter()
        .find(|d| d.hand_id == 1 && d.street == "river")
    {
        assert_eq!(river_diff.old_source, "subgame");
        assert_eq!(river_diff.old_dec, "guard");
        assert!(!river_diff.new_source.is_empty());
        assert!(!river_diff.new_dec.is_empty());
    }

    /* Also confirm a forced source/dec mismatch populates ReplaySpotDiff metadata verbatim. */
    let diff_log = "\
[MATCH_START] id=test-src-dec seat=0 blinds=50/100 stack=10000 players=2 seats=[s0:Hero,s1:Villain]
[GAME] h=1 s=preflop pos=SB hole=4d2s board=- pot=150 call=50 stack=9950 bb=100 b=167 src=pfhu dec=guard raw=[0,0,0,0,0,0,0,0] act=all_in guards=[\"PF_DISCIPLINE_GUARD\"] opp=UNK(50/25) ms=0
[HAND] h=1 board=- pot=100 win=[s1:+150]
";
    let diff_summary = replay_match_log_str(
        "synthetic_diff.log",
        diff_log,
        &strategy_map,
        None,
        false,
        0.0,
        7,
    );
    assert_eq!(diff_summary.diffs.len(), 1);
    let d = &diff_summary.diffs[0];
    assert_eq!(d.old_source, "pfhu");
    assert_eq!(d.old_dec, "guard");
    assert_eq!(d.new_source, "fallback");
    assert!(!d.new_dec.is_empty());
}
