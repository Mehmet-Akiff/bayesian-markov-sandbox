export interface MontyHallExact {
  doors: number;
  openedGoatDoors: number;
  stay: number;
  switch: number;
}

export interface GamblersRuinExact {
  winProbability: number;
  expectedDuration: number;
}

export interface GamblersRuinTrialResult {
  won: boolean;
  steps: number;
}

export function montyHallExact(
  doors: number,
  openedGoatDoors: number,
): MontyHallExact {
  if (!Number.isInteger(doors) || doors < 3) {
    throw new Error('Monty Hall requires integer doors N >= 3');
  }
  if (
    !Number.isInteger(openedGoatDoors) ||
    openedGoatDoors < 1 ||
    openedGoatDoors > doors - 2
  ) {
    throw new Error(
      `openedGoatDoors k must satisfy 1 <= k <= N - 2 (got k=${openedGoatDoors}, N=${doors})`,
    );
  }
  const stay = 1 / doors;
  const sw = (doors - 1) / (doors * (doors - 1 - openedGoatDoors));
  return {
    doors,
    openedGoatDoors,
    stay,
    switch: sw,
  };
}

export function simulateMontyHallTrial(
  doors: number,
  openedGoatDoors: number,
  doSwitch: boolean,
  rng: () => number = Math.random,
): boolean {
  if (doors < 3 || openedGoatDoors < 1 || openedGoatDoors > doors - 2) {
    throw new Error('Invalid Monty Hall configuration');
  }
  const carDoor = Math.floor(rng() * doors);
  const initialPick = Math.floor(rng() * doors);

  if (!doSwitch) {
    return initialPick === carDoor;
  }

  // Host opens k goat doors that are neither carDoor nor initialPick.
  // Remaining unopened switchable doors = (doors - 1 - openedGoatDoors).
  if (initialPick === carDoor) {
    // Switching away from the car always loses.
    return false;
  }
  // If car != initialPick, car is among the (doors - 1 - openedGoatDoors) remaining doors.
  const remainingSwitchDoors = doors - 1 - openedGoatDoors;
  const chosenSwitchIndex = Math.floor(rng() * remainingSwitchDoors);
  return chosenSwitchIndex === 0;
}

export function birthdayExactProbability(
  groupSize: number,
  days = 365,
): number {
  if (groupSize <= 1) return 0;
  if (groupSize > days) return 1;
  let probDistinct = 1;
  for (let i = 0; i < groupSize; i++) {
    probDistinct *= 1 - i / days;
  }
  return 1 - probDistinct;
}

export function simulateBirthdayTrial(
  groupSize: number,
  rng: () => number = Math.random,
  days = 365,
): boolean {
  if (groupSize <= 1) return false;
  if (groupSize > days) return true;
  const seen = new Uint8Array(days);
  for (let i = 0; i < groupSize; i++) {
    const day = Math.floor(rng() * days);
    if (seen[day] === 1) return true;
    seen[day] = 1;
  }
  return false;
}

export function gamblersRuinExact(
  startFortune: number,
  targetFortune: number,
  p: number,
): GamblersRuinExact {
  if (targetFortune < 1 || startFortune < 0 || startFortune > targetFortune) {
    throw new Error('Require targetFortune >= 1 and 0 <= startFortune <= targetFortune');
  }
  if (p < 0 || p > 1) {
    throw new Error('Probability p must be in [0, 1]');
  }
  if (startFortune === 0) {
    return { winProbability: 0, expectedDuration: 0 };
  }
  if (startFortune === targetFortune) {
    return { winProbability: 1, expectedDuration: 0 };
  }
  if (p === 0) {
    return { winProbability: 0, expectedDuration: startFortune };
  }
  if (p === 1) {
    return { winProbability: 1, expectedDuration: targetFortune - startFortune };
  }

  const i = startFortune;
  const N = targetFortune;
  const q = 1 - p;

  if (Math.abs(p - 0.5) < 1e-12) {
    return {
      winProbability: i / N,
      expectedDuration: i * (N - i),
    };
  }

  let winProbability: number;
  if (p > 0.5) {
    // r = q / p < 1: safe against overflow for arbitrary N
    const r = q / p;
    const ri = Math.pow(r, i);
    const rN = Math.pow(r, N);
    winProbability = (1 - ri) / (1 - rN);
  } else {
    // p < 0.5 => s = p / q < 1: overflow-safe formulation (s^(N-i) - s^N) / (1 - s^N)
    const s = p / q;
    const sNi = Math.pow(s, N - i);
    const sN = Math.pow(s, N);
    winProbability = (sNi - sN) / (1 - sN);
  }

  const expectedDuration = i / (q - p) - (N / (q - p)) * winProbability;
  return {
    winProbability,
    expectedDuration,
  };
}

export function simulateGamblersRuinTrial(
  startFortune: number,
  targetFortune: number,
  p: number,
  rng: () => number = Math.random,
  maxSteps = 200000,
): GamblersRuinTrialResult {
  let fortune = startFortune;
  let steps = 0;
  while (fortune > 0 && fortune < targetFortune && steps < maxSteps) {
    fortune += rng() < p ? 1 : -1;
    steps++;
  }
  return {
    won: fortune >= targetFortune,
    steps,
  };
}
