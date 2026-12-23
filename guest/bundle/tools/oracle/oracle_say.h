// oracle_say.h: what the probes that run each case in a process of its own share: a line
// "key=value" a finding and "stage=NAME" before each step, each flushed, so a case that dies
// leaves what it had reached.
#ifndef ORACLE_SAY_H
#define ORACLE_SAY_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>

static inline void say(const char *key, NSString *value) {
  printf("%s=%s\n", key, value.UTF8String);
  fflush(stdout);
}

static inline void stage(const char *name) {
  printf("stage=%s\n", name);
  fflush(stdout);
}

static inline NSString *statusName(MTLCommandBufferStatus s) {
  switch (s) {
    case MTLCommandBufferStatusNotEnqueued: return @"NotEnqueued";
    case MTLCommandBufferStatusEnqueued: return @"Enqueued";
    case MTLCommandBufferStatusCommitted: return @"Committed";
    case MTLCommandBufferStatusScheduled: return @"Scheduled";
    case MTLCommandBufferStatusCompleted: return @"Completed";
    case MTLCommandBufferStatusError: return @"Error";
  }
  return @"?";
}

// The device whose name holds `want` (case-insensitive), or nil.
static inline id<MTLDevice> pickDevice(const char *want) {
  for (id<MTLDevice> d in MTLCopyAllDevices()) {
    if ([d.name rangeOfString:@(want) options:NSCaseInsensitiveSearch].location != NSNotFound) {
      return d;
    }
  }
  return nil;
}

#endif
