/*! SubgameSolver Local Convergence & Root-Regret Diagnostics Runner */

use lil_poker_mccfr::{
    cfr::{SubgameContext, SubgameRequest, SubgameSolver},
    game::{
        config::{
            BIG_BLIND, CALL_CHECK, RAISE_HALF_POT, RAISE_MIN, ROUND_FLOP, ROUND_RIVER, ROUND_TURN,
        },
        holdem::{Card, Rank, RoundHistory, Suit},
    },
    sim::CompactStrategy,
};

pub(crate) fn run_subgame_diagnostics(strategy_path: &str) {
    let loaded = CompactStrategy::load_any_if_exists(strategy_path);
    let source = loaded.as_ref().map(|(s, _)| s);

    let flop_srp_board = [
        Card::new(Rank::Ace, Suit::Hearts),
        Card::new(Rank::Ten, Suit::Spades),
        Card::new(Rank::Four, Suit::Clubs),
    ];
    let flop_3bet_board = [
        Card::new(Rank::Ten, Suit::Diamonds),
        Card::new(Rank::Eight, Suit::Spades),
        Card::new(Rank::Two, Suit::Diamonds),
    ];
    let turn_board = [
        Card::new(Rank::Ace, Suit::Hearts),
        Card::new(Rank::Ten, Suit::Spades),
        Card::new(Rank::Four, Suit::Clubs),
        Card::new(Rank::Two, Suit::Spades),
    ];
    let river_board = [
        Card::new(Rank::Ace, Suit::Hearts),
        Card::new(Rank::Ten, Suit::Spades),
        Card::new(Rank::Four, Suit::Clubs),
        Card::new(Rank::Two, Suit::Spades),
        Card::new(Rank::Seven, Suit::Diamonds),
    ];
    let mut flop_srp_hist = [RoundHistory::new(); 4];
    flop_srp_hist[0].push(RAISE_MIN);
    flop_srp_hist[0].push(CALL_CHECK);
    flop_srp_hist[1].push(CALL_CHECK);
    let mut three_bet_hist = [RoundHistory::new(); 4];
    three_bet_hist[0].push(RAISE_MIN);
    three_bet_hist[0].push(RAISE_HALF_POT);
    three_bet_hist[0].push(CALL_CHECK);
    three_bet_hist[1].push(CALL_CHECK);
    let mut turn_hist = [RoundHistory::new(); 4];
    turn_hist[0].push(RAISE_MIN);
    turn_hist[0].push(CALL_CHECK);
    turn_hist[2].push(CALL_CHECK);
    let mut river_hist = [RoundHistory::new(); 4];
    river_hist[0].push(RAISE_MIN);
    river_hist[0].push(CALL_CHECK);
    river_hist[2].push(RAISE_MIN);

    let cases = [
        (
            "Flop SRP (AcKs on AhTs4c)",
            SubgameRequest {
                hole: [
                    Card::new(Rank::Ace, Suit::Clubs),
                    Card::new(Rank::King, Suit::Spades),
                ],
                board: &flop_srp_board,
                round: ROUND_FLOP,
                my_player: 0,
                contributions: [BIG_BLIND * 5 / 2, BIG_BLIND * 5 / 2],
                raises_this_round: 0,
                opp_vpip: Some(0.32),
                opp_pfr: Some(0.22),
                opp_aggression: Some(1.3),
                opp_profile: None,
            },
            flop_srp_hist,
        ),
        (
            "Flop 3-Bet (QdJd on Td8s2d)",
            SubgameRequest {
                hole: [
                    Card::new(Rank::Queen, Suit::Diamonds),
                    Card::new(Rank::Jack, Suit::Diamonds),
                ],
                board: &flop_3bet_board,
                round: ROUND_FLOP,
                my_player: 0,
                contributions: [BIG_BLIND * 9, BIG_BLIND * 9],
                raises_this_round: 0,
                opp_vpip: Some(0.32),
                opp_pfr: Some(0.22),
                opp_aggression: Some(1.3),
                opp_profile: None,
            },
            three_bet_hist,
        ),
        (
            "Turn 2-Street (AcKs on AhTs4c2s)",
            SubgameRequest {
                hole: [
                    Card::new(Rank::Ace, Suit::Clubs),
                    Card::new(Rank::King, Suit::Spades),
                ],
                board: &turn_board,
                round: ROUND_TURN,
                my_player: 0,
                contributions: [BIG_BLIND * 6, BIG_BLIND * 6],
                raises_this_round: 0,
                opp_vpip: Some(0.32),
                opp_pfr: Some(0.22),
                opp_aggression: Some(1.3),
                opp_profile: None,
            },
            turn_hist,
        ),
        (
            "River Defense (QsJs vs bet on AhTs4c2s7d)",
            SubgameRequest {
                hole: [
                    Card::new(Rank::Queen, Suit::Spades),
                    Card::new(Rank::Jack, Suit::Spades),
                ],
                board: &river_board,
                round: ROUND_RIVER,
                my_player: 1,
                contributions: [BIG_BLIND * 10, BIG_BLIND * 5],
                raises_this_round: 1,
                opp_vpip: Some(0.35),
                opp_pfr: Some(0.25),
                opp_aggression: Some(1.5),
                opp_profile: None,
            },
            river_hist,
        ),
        (
            "River Bluff-Catch (AsKh vs bet on AhTs4c2s7d)",
            SubgameRequest {
                hole: [
                    Card::new(Rank::Ace, Suit::Spades),
                    Card::new(Rank::King, Suit::Hearts),
                ],
                board: &river_board,
                round: ROUND_RIVER,
                my_player: 1,
                contributions: [BIG_BLIND * 10, BIG_BLIND * 5],
                raises_this_round: 1,
                opp_vpip: Some(0.35),
                opp_pfr: Some(0.25),
                opp_aggression: Some(1.5),
                opp_profile: None,
            },
            river_hist,
        ),
    ];

    println!("============================================================");
    println!("       🧭  SubgameSolver Local Convergence Diagnostics      ");
    println!("============================================================");
    let mut ctx = SubgameContext::new();
    let warmup_solver = SubgameSolver::new(100).with_adaptive(false);
    let _ = warmup_solver.solve_with_source_arr(&cases[0].1, &cases[0].2, source, Some(&mut ctx));
    for (label, req, hist) in cases {
        println!("Spot: {label}");
        for iters in [1_000usize, 2_500, 5_000] {
            ctx.reset_hand();
            let solver = SubgameSolver::new(iters).with_adaptive(false);
            let report = solver.evaluate_root_convergence(&req, &hist, source, Some(&mut ctx));
            let p = report.root_probs;
            println!(
                "  iters={:<4} | root_ev={:+7.1} | br_ev={:+7.1} | regret={:.3} BB | time={:6.2} ms | probs=[F:{:.2} C:{:.2} r1:{:.2} r2:{:.2} r3:{:.2} A:{:.2}]",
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
            );
        }
    }
    println!("============================================================\n");
}
