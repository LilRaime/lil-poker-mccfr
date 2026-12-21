/*! SubgameSolver Local Convergence & Root-Regret Diagnostics Runner */

use lil_poker_mccfr::{
    cfr::{SubgameContext, SubgameRequest, SubgameSolver, subgame::SubgameExploitabilityReport},
    game::{
        config::{
            BIG_BLIND, CALL_CHECK, RAISE_HALF_POT, RAISE_MIN, ROUND_FLOP, ROUND_RIVER, ROUND_TURN,
        },
        holdem::{Card, Rank, RoundHistory, Suit},
    },
    sim::CompactStrategy,
};

const FLOP_SRP_BOARD: [Card; 3] = [
    Card {
        rank: Rank::Ace,
        suit: Suit::Hearts,
    },
    Card {
        rank: Rank::Ten,
        suit: Suit::Spades,
    },
    Card {
        rank: Rank::Four,
        suit: Suit::Clubs,
    },
];
const FLOP_3BET_BOARD: [Card; 3] = [
    Card {
        rank: Rank::Ten,
        suit: Suit::Diamonds,
    },
    Card {
        rank: Rank::Eight,
        suit: Suit::Spades,
    },
    Card {
        rank: Rank::Two,
        suit: Suit::Diamonds,
    },
];
const TURN_BOARD: [Card; 4] = [
    Card {
        rank: Rank::Ace,
        suit: Suit::Hearts,
    },
    Card {
        rank: Rank::Ten,
        suit: Suit::Spades,
    },
    Card {
        rank: Rank::Four,
        suit: Suit::Clubs,
    },
    Card {
        rank: Rank::Two,
        suit: Suit::Spades,
    },
];
const RIVER_BOARD: [Card; 5] = [
    Card {
        rank: Rank::Ace,
        suit: Suit::Hearts,
    },
    Card {
        rank: Rank::Ten,
        suit: Suit::Spades,
    },
    Card {
        rank: Rank::Four,
        suit: Suit::Clubs,
    },
    Card {
        rank: Rank::Two,
        suit: Suit::Spades,
    },
    Card {
        rank: Rank::Seven,
        suit: Suit::Diamonds,
    },
];

struct DiagnosticSpot {
    label: &'static str,
    req: SubgameRequest<'static>,
    hist: [RoundHistory; 4],
}

fn build_round_histories(pf: &[u8], flop: &[u8], turn: &[u8]) -> [RoundHistory; 4] {
    let mut h = [RoundHistory::new(); 4];
    for &a in pf {
        h[0].push(a);
    }
    for &a in flop {
        h[1].push(a);
    }
    for &a in turn {
        h[2].push(a);
    }
    h
}

fn default_diagnostic_spots() -> [DiagnosticSpot; 5] {
    [
        DiagnosticSpot {
            label: "Flop SRP (AcKs on AhTs4c)",
            req: SubgameRequest {
                hole: [
                    Card::new(Rank::Ace, Suit::Clubs),
                    Card::new(Rank::King, Suit::Spades),
                ],
                board: &FLOP_SRP_BOARD,
                round: ROUND_FLOP,
                my_player: 0,
                contributions: [BIG_BLIND * 5 / 2, BIG_BLIND * 5 / 2],
                raises_this_round: 0,
                opp_vpip: Some(0.32),
                opp_pfr: Some(0.22),
                opp_aggression: Some(1.3),
                opp_profile: None,
                ..Default::default()
            },
            hist: build_round_histories(&[RAISE_MIN, CALL_CHECK], &[CALL_CHECK], &[]),
        },
        DiagnosticSpot {
            label: "Flop 3-Bet (QdJd on Td8s2d)",
            req: SubgameRequest {
                hole: [
                    Card::new(Rank::Queen, Suit::Diamonds),
                    Card::new(Rank::Jack, Suit::Diamonds),
                ],
                board: &FLOP_3BET_BOARD,
                round: ROUND_FLOP,
                my_player: 0,
                contributions: [BIG_BLIND * 9, BIG_BLIND * 9],
                raises_this_round: 0,
                opp_vpip: Some(0.32),
                opp_pfr: Some(0.22),
                opp_aggression: Some(1.3),
                opp_profile: None,
                ..Default::default()
            },
            hist: build_round_histories(
                &[RAISE_MIN, RAISE_HALF_POT, CALL_CHECK],
                &[CALL_CHECK],
                &[],
            ),
        },
        DiagnosticSpot {
            label: "Turn 2-Street (AcKs on AhTs4c2s)",
            req: SubgameRequest {
                hole: [
                    Card::new(Rank::Ace, Suit::Clubs),
                    Card::new(Rank::King, Suit::Spades),
                ],
                board: &TURN_BOARD,
                round: ROUND_TURN,
                my_player: 0,
                contributions: [BIG_BLIND * 6, BIG_BLIND * 6],
                raises_this_round: 0,
                opp_vpip: Some(0.32),
                opp_pfr: Some(0.22),
                opp_aggression: Some(1.3),
                opp_profile: None,
                ..Default::default()
            },
            hist: build_round_histories(&[RAISE_MIN, CALL_CHECK], &[], &[CALL_CHECK]),
        },
        DiagnosticSpot {
            label: "River Defense (QsJs vs bet on AhTs4c2s7d)",
            req: SubgameRequest {
                hole: [
                    Card::new(Rank::Queen, Suit::Spades),
                    Card::new(Rank::Jack, Suit::Spades),
                ],
                board: &RIVER_BOARD,
                round: ROUND_RIVER,
                my_player: 1,
                contributions: [BIG_BLIND * 10, BIG_BLIND * 5],
                raises_this_round: 1,
                opp_vpip: Some(0.35),
                opp_pfr: Some(0.25),
                opp_aggression: Some(1.5),
                opp_profile: None,
                ..Default::default()
            },
            hist: build_round_histories(&[RAISE_MIN, CALL_CHECK], &[], &[RAISE_MIN]),
        },
        DiagnosticSpot {
            label: "River Bluff-Catch (AsKh vs bet on AhTs4c2s7d)",
            req: SubgameRequest {
                hole: [
                    Card::new(Rank::Ace, Suit::Spades),
                    Card::new(Rank::King, Suit::Hearts),
                ],
                board: &RIVER_BOARD,
                round: ROUND_RIVER,
                my_player: 1,
                contributions: [BIG_BLIND * 10, BIG_BLIND * 5],
                raises_this_round: 1,
                opp_vpip: Some(0.35),
                opp_pfr: Some(0.25),
                opp_aggression: Some(1.5),
                opp_profile: None,
                ..Default::default()
            },
            hist: build_round_histories(&[RAISE_MIN, CALL_CHECK], &[], &[RAISE_MIN]),
        },
    ]
}

fn print_convergence_row(report: &SubgameExploitabilityReport) {
    let p = report.root_probs;
    println!(
        "  iters={:<4} | root_ev={:+7.1} | br_ev={:+7.1} | regret={:.3} BB | time={:6.2} ms | probs=[F:{:.2} C:{:.2} r1:{:.2} r2:{:.2} r3:{:.2} P:{:.2} O:{:.2} A:{:.2}]",
        report.iterations,
        report.root_ev_chips,
        report.best_response_ev_chips,
        report.root_regret_bb,
        report.solve_ms,
        p[0],
        p[1],
        p[2],
        p[3],
        p[4],
        p[5],
        p[6],
        p[7],
    );
}

pub(crate) fn run_subgame_diagnostics(strategy_path: &str) {
    let loaded = CompactStrategy::load_any_if_exists(strategy_path);
    let source = loaded.as_ref().map(|(s, _)| s);
    let spots = default_diagnostic_spots();

    println!("============================================================");
    println!("       🧭  SubgameSolver Local Convergence Diagnostics      ");
    println!("============================================================");
    let mut ctx = SubgameContext::new();
    let warmup_solver = SubgameSolver::new(100).with_adaptive(false);
    let _ =
        warmup_solver.solve_with_source_arr(&spots[0].req, &spots[0].hist, source, Some(&mut ctx));
    for spot in spots {
        println!("Spot: {}", spot.label);
        for iters in [1_000usize, 2_500, 5_000] {
            ctx.reset_hand();
            let solver = SubgameSolver::new(iters).with_adaptive(false);
            let report =
                solver.evaluate_root_convergence(&spot.req, &spot.hist, source, Some(&mut ctx));
            print_convergence_row(&report);
        }
    }
    println!("============================================================\n");
}
