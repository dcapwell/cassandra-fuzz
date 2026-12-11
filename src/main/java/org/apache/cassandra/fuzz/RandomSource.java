/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package org.apache.cassandra.fuzz;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.EnumSet;
import java.util.Iterator;
import java.util.List;
import java.util.Objects;
import java.util.Optional;
import java.util.SequencedSet;
import java.util.Set;
import java.util.SortedSet;
import java.util.function.Predicate;
import java.util.random.RandomGenerator;

/**
 * Rich random source used throughout {@code cassandra-fuzz}.
 * <p>
 * Mirrors the core methods of {@link RandomGenerator} while adding property-testing helpers
 * ({@link #fork()}, {@link #decide(double)}, {@link #pick(List)}, {@link #pickInt(int, int, int...)},
 * biased distributions, etc.). Use {@link #asJdkRandom()} to interoperate with JDK APIs expecting
 * a {@link RandomGenerator}, and {@link #wrap(RandomGenerator)} to adapt any JDK {@link RandomGenerator}.
 */
public interface RandomSource {
    static RandomSource create(long seed) {
        return WrappedRandomSource.create(seed);
    }

    static RandomSource wrap(RandomGenerator delegate) {
        Objects.requireNonNull(delegate, "delegate");
        return new WrappedRandomSource(delegate);
    }

    static long nextSeed() {
        return WrappedRandomSource.nextSeed();
    }

    /**
     * Returns a {@link RandomGenerator} backed by this random source for interop with JDK APIs.
     * <p>
     * The default implementation returns a delegating adapter that routes all {@link RandomGenerator}
     * methods back to this {@link RandomSource}, so decorators (such as {@link ValidatingRandomSource})
     * are not bypassed.
     */
    default RandomGenerator asJdkRandom() {
        RandomSource self = this;
        return new RandomGenerator() {
            @Override
            public void nextBytes(byte[] bytes) {
                self.nextBytes(bytes);
            }

            @Override
            public boolean nextBoolean() {
                return self.nextBoolean();
            }

            @Override
            public int nextInt() {
                return self.nextInt();
            }

            @Override
            public int nextInt(int bound) {
                return self.nextInt(bound);
            }

            @Override
            public int nextInt(int origin, int bound) {
                return self.nextInt(origin, bound);
            }

            @Override
            public long nextLong() {
                return self.nextLong();
            }

            @Override
            public long nextLong(long bound) {
                return self.nextLong(bound);
            }

            @Override
            public long nextLong(long origin, long bound) {
                return self.nextLong(origin, bound);
            }

            @Override
            public float nextFloat() {
                return self.nextFloat();
            }

            @Override
            public float nextFloat(float bound) {
                return self.nextFloat(bound);
            }

            @Override
            public float nextFloat(float origin, float bound) {
                return self.nextFloat(origin, bound);
            }

            @Override
            public double nextDouble() {
                return self.nextDouble();
            }

            @Override
            public double nextDouble(double bound) {
                return self.nextDouble(bound);
            }

            @Override
            public double nextDouble(double origin, double bound) {
                return self.nextDouble(origin, bound);
            }

            @Override
            public double nextGaussian() {
                return self.nextGaussian();
            }

            @Override
            public double nextGaussian(double mean, double stddev) {
                return self.nextGaussian(mean, stddev);
            }
        };
    }

    /**
     * Creates an independent child {@link RandomSource}. Uses {@link RandomGenerator.SplittableGenerator#split()}
     * when supported by the underlying generator, otherwise seeds a new generator from {@link #nextLong()}.
     */
    default RandomSource fork() {
        RandomGenerator jdk = asJdkRandom();
        if (jdk instanceof RandomGenerator.SplittableGenerator splittable) {
            return wrap(splittable.split());
        }
        return create(nextLong());
    }

    void nextBytes(byte[] bytes);

    boolean nextBoolean();

    /**
     * Returns true with a probability of {@code chance}. Logically equivalent to {@code nextFloat() < chance}.
     */
    default boolean decide(float chance) {
        return nextFloat() < chance;
    }

    /**
     * Returns true with a probability of {@code chance}. Logically equivalent to {@code nextDouble() < chance}.
     */
    default boolean decide(double chance) {
        return nextDouble() < chance;
    }

    int nextInt();

    int nextInt(int bound);

    int nextInt(int origin, int bound);

    default int nextBiasedInt(int minInclusive, int median, int maxExclusive) {
        checkBiasedUniform(minInclusive, median, maxExclusive);
        return nextBoolean()
                ? (minInclusive == median ? median : nextInt(minInclusive, median))
                : nextInt(median, maxExclusive);
    }

    long nextLong();

    long nextLong(long bound);

    long nextLong(long origin, long bound);

    default long nextBiasedLong(long minInclusive, long median, long maxExclusive) {
        checkBiasedUniform(minInclusive, median, maxExclusive);
        return nextBoolean()
                ? (minInclusive == median ? median : nextLong(minInclusive, median))
                : nextLong(median, maxExclusive);
    }

    private static void checkBiasedUniform(long minInclusive, long median, long maxExclusive) {
        if (minInclusive > median) {
            throw new IllegalArgumentException(
                    String.format("Min (%s) should be equal to or less than median (%d).", minInclusive, median));
        }
        if (median >= maxExclusive) {
            throw new IllegalArgumentException(
                    String.format("Median (%s) should be less than max (%d).", median, maxExclusive));
        }
    }

    /**
     * Generates an {@code int} in {@code [minInclusive, maxInclusive]} distributed uniformly in log2 space,
     * spreading samples evenly across orders of magnitude.
     */
    default int nextLog2UniformInt(int minInclusive, int maxInclusive) {
        return Math.toIntExact(nextLog2UniformLong(minInclusive, maxInclusive));
    }

    /**
     * Generates a {@code long} in {@code [minInclusive, maxInclusive]} distributed uniformly in log2 space,
     * spreading samples evenly across orders of magnitude.
     */
    default long nextLog2UniformLong(long minInclusive, long maxInclusive) {
        if (minInclusive < 0 || minInclusive > maxInclusive) {
            throw new IllegalArgumentException(
                    "Expected 0 <= minInclusive <= maxInclusive; got [" + minInclusive + ", " + maxInclusive + "]");
        }
        if (minInclusive == maxInclusive) return minInclusive;
        double logMin = Math.log((double) Math.max(1L, minInclusive)) / Math.log(2.0);
        double logMax = Math.log((double) Math.max(1L, maxInclusive)) / Math.log(2.0);
        double sample = Math.pow(2.0, logMin + nextDouble() * (logMax - logMin));
        long result = Math.round(sample);
        return Math.clamp(result, minInclusive, maxInclusive);
    }

    /**
     * Generates a quantized log2-uniform {@code long} in {@code [minInclusive, maxInclusive]} across
     * {@code quantizations} discrete logarithmic buckets.
     */
    default long nextQuantizedLog2UniformLong(long minInclusive, long maxInclusive, int quantizations) {
        if (quantizations <= 0) {
            throw new IllegalArgumentException("quantizations must be positive; got " + quantizations);
        }
        if (minInclusive < 0 || minInclusive > maxInclusive) {
            throw new IllegalArgumentException(
                    "Expected 0 <= minInclusive <= maxInclusive; got [" + minInclusive + ", " + maxInclusive + "]");
        }
        if (minInclusive == maxInclusive || quantizations == 1) return minInclusive;
        int bucket = nextInt(quantizations);
        double fraction = (double) bucket / (quantizations - 1);
        double logMin = Math.log((double) Math.max(1L, minInclusive)) / Math.log(2.0);
        double logMax = Math.log((double) Math.max(1L, maxInclusive)) / Math.log(2.0);
        long result = Math.round(Math.pow(2.0, logMin + fraction * (logMax - logMin)));
        return Math.clamp(result, minInclusive, maxInclusive);
    }

    /**
     * Generates a quantized log2-uniform {@code float} in {@code (0, 1]} across {@code quantizations}
     * discrete buckets (useful for spreading probabilities across orders of magnitude).
     */
    default float nextQuantizedLog2UniformFloat(int quantizations) {
        if (quantizations <= 0) {
            throw new IllegalArgumentException("quantizations must be positive; got " + quantizations);
        }
        int bucket = nextInt(quantizations);
        return (float) Math.pow(2.0, -bucket);
    }

    float nextFloat();

    float nextFloat(float bound);

    float nextFloat(float origin, float bound);

    double nextDouble();

    double nextDouble(double bound);

    double nextDouble(double origin, double bound);

    double nextGaussian();

    double nextGaussian(double mean, double stddev);

    default int pickInt(int first, int second, int... rest) {
        int offset = nextInt(0, rest.length + 2);
        return switch (offset) {
            case 0 -> first;
            case 1 -> second;
            default -> rest[offset - 2];
        };
    }

    default int pickInt(int[] array) {
        return pickInt(array, 0, array.length);
    }

    default int pickInt(int[] array, int offset, int length) {
        Objects.checkFromIndexSize(offset, length, array.length);
        if (length == 1) return array[offset];
        return array[nextInt(offset, offset + length)];
    }

    default long pickLong(long first, long second, long... rest) {
        int offset = nextInt(0, rest.length + 2);
        return switch (offset) {
            case 0 -> first;
            case 1 -> second;
            default -> rest[offset - 2];
        };
    }

    default long pickLong(long[] array) {
        return pickLong(array, 0, array.length);
    }

    default long pickLong(long[] array, int offset, int length) {
        Objects.checkFromIndexSize(offset, length, array.length);
        if (length == 1) return array[offset];
        return array[nextInt(offset, offset + length)];
    }

    default <T> T pickOrderedSet(SequencedSet<T> set) {
        if (set.isEmpty()) throw new IllegalStateException("can not pick from an empty collection");
        if (set.size() == 1) return set.getFirst();
        int offset = nextInt(0, set.size());
        Iterator<T> it = set.iterator();
        for (int i = 0; i < offset; i++) it.next();
        return it.next();
    }

    default <T extends Enum<T>> T pickOrderedSet(EnumSet<T> set) {
        if (set.isEmpty()) throw new IllegalStateException("can not pick from an empty collection");
        Iterator<T> it = set.iterator();
        if (set.size() == 1) return it.next();
        int offset = nextInt(0, set.size());
        for (int i = 0; i < offset; i++) it.next();
        return it.next();
    }

    default <T extends Comparable<? super T>> T pickUnorderedSet(Set<T> set) {
        if (set.isEmpty()) throw new IllegalStateException("can not pick from an empty collection");
        if (set.size() == 1) return set.iterator().next();
        if (set instanceof SortedSet<T> sorted) return pickOrderedSet(sorted);
        List<T> values = new ArrayList<>(set);
        // Non-ordered sets may have different iteration order on different environments, which would make a seed
        // produce different histories. Sort first to keep selection deterministic.
        values.sort(Comparator.naturalOrder());
        return pick(values);
    }

    @SuppressWarnings("unchecked")
    default <T> T pick(T first, T second, T... rest) {
        int offset = nextInt(0, rest.length + 2);
        return switch (offset) {
            case 0 -> first;
            case 1 -> second;
            default -> rest[offset - 2];
        };
    }

    default <T> T pick(T[] array) {
        return array[nextInt(array.length)];
    }

    default <T> T pick(List<T> values) {
        return pick(values, 0, values.size());
    }

    @SuppressWarnings("ArgumentSelectionDefectChecker")
    default <T> T pick(List<T> values, int offset, int length) {
        Objects.checkFromIndexSize(offset, length, values.size());
        if (length == 1) return values.get(offset);
        return values.get(nextInt(offset, offset + length));
    }

    /**
     * Picks a uniformly random element from {@code values} that satisfies {@code filter},
     * or {@link Optional#empty()} if no elements match.
     */
    default <T> Optional<T> pick(List<T> values, Predicate<? super T> filter) {
        Objects.requireNonNull(values, "values");
        Objects.requireNonNull(filter, "filter");
        List<T> matching = new ArrayList<>();
        for (T value : values) {
            if (filter.test(value)) {
                matching.add(value);
            }
        }
        if (matching.isEmpty()) return Optional.empty();
        return Optional.of(pick(matching));
    }
}
