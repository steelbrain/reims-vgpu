// probe_common.h: the clocks and the samples the timing probes share.
#ifndef PROBE_COMMON_H
#define PROBE_COMMON_H

#import <Foundation/Foundation.h>
#include <mach/mach_time.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>

static inline double now(void)
{
	static mach_timebase_info_data_t tb;
	if (tb.denom == 0)
		mach_timebase_info(&tb);
	return (double)mach_absolute_time() * tb.numer / tb.denom / 1e9;
}

static inline double unixNow(void)
{
	struct timeval tv;
	gettimeofday(&tv, NULL);
	return tv.tv_sec + tv.tv_usec / 1e6;
}

static inline int cmpDouble(const void *a, const void *b)
{
	const double x = *(const double *)a, y = *(const double *)b;
	return x < y ? -1 : x > y;
}

// Samples of one step, in microseconds.
typedef struct {
	double *v;
	size_t n, cap;
} Samples;

static inline void add(Samples *s, double seconds)
{
	if (s->n == s->cap) {
		s->cap = s->cap ? s->cap * 2 : 256;
		s->v = realloc(s->v, s->cap * sizeof(double));
	}
	s->v[s->n++] = seconds * 1e6;
}

static inline double pct(const Samples *s, double p)
{
	if (s->n == 0)
		return NAN;
	double *c = malloc(s->n * sizeof(double));
	memcpy(c, s->v, s->n * sizeof(double));
	qsort(c, s->n, sizeof(double), cmpDouble);
	size_t i = (size_t)(p * (s->n - 1) + 0.5);
	const double r = c[i];
	free(c);
	return r;
}

// "KEY_us=P50 KEY_p99=P99" of the samples.
static inline NSString *st(const char *key, const Samples *s)
{
	return [NSString stringWithFormat:@"%s_us=%.1f %s_p99=%.1f", key, pct(s, 0.5), key, pct(s, 0.99)];
}

static inline void drop(Samples *s)
{
	free(s->v);
	*s = (Samples){0};
}

#endif
