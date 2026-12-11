/*
 * Copyright (C) 2026. See COPYRIGHT in top-level directory.
 */

/** Pool mode: one window for the lifetime of ARMCI, sub-allocated.
  *
  * Normally every ARMCI_Malloc creates a window (MPI_Win_allocate), and every
  * ARMCI_Free destroys it.  In pool mode (ARMCI_GMR_LOOKUP=pool, and only if
  * a shm limit was set before ARMCI_Init) ARMCI_Init creates a single window
  * of ARMCI_SHM_LIMIT bytes on every process, with the ordinary gmr_create(),
  * and ARMCI_Malloc / ARMCI_Free carve allocations out of it.  Consequences:
  *
  *   - gmr_lookup() is a range check against that one window
  *     (see PoolRegistry in gmr_registry.cc);
  *   - there is one window to flush and one epoch for the whole run;
  *   - ARMCI_Malloc is one MPI_Allgather of the {base, size} slices and
  *     ARMCI_Free is a flush and a barrier; neither creates or destroys an
  *     MPI window.
  *
  * Allocation is local: every process manages its own slab, so sizes and
  * offsets may differ between processes, exactly as ARMCI_Malloc allows.
  * ARMCI_Malloc_group on a subgroup works the same way, because the
  * window spans ARMCI_GROUP_WORLD and the allgather only spans the subgroup.
  *
  * SlabPool is the allocator: best fit over a free list that is kept
  * coalesced.  ARMCI_Malloc is called at most thousands of times, so a
  * std::map is plenty.  Blocks are carved from the start of a free block, so
  * the stack-like allocation pattern of many applications (allocate A, B, C;
  * free C, B, A) returns the slab to a single free block.
  *
  * If the slab is exhausted ARMCI aborts with a message.  Choosing a valid
  * limit is the user's responsibility; so is MPI_Win_allocate accepting it.
  *
  * With ARMCI_CHECK_POINTERS=1 (off by default) every process also remembers
  * the live allocations of all the processes in the group, which lets
  * gmr_lookup() reject a pointer that is inside the slab but not inside a
  * live allocation (use after free, or beyond an allocation's end).  This
  * costs one more MPI_Allgather per ARMCI_Free and O(live allocations)
  * memory per process.
  */

#include <mpi.h>
#include <map>
#include <new>
#include <vector>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

extern "C" {
#include <armciconf.h>
#include <armci_internals.h>
#include <debug.h>
#include "gmr_registry.h"
#include "gmr_pool.h"
}

#ifdef HAVE_PTHREADS
#  include <pthread.h>
#endif

namespace {

/* ------------------------------------------------------------------------- */

/** Best-fit allocator over [base, base+size) with a coalescing free list.
  * It never touches the memory it manages (all bookkeeping is in std::map),
  * so the slab can be anything, including memory that is remotely accessible. */
class SlabPool {
public:
  static const size_t kAlign = 64;

  SlabPool(void *base, size_t size) : cap(0) {
    uintptr_t lo = ((uintptr_t) base + (kAlign - 1)) & ~(uintptr_t) (kAlign - 1);
    uintptr_t hi = (uintptr_t) base + size;
    if (hi > lo) {
      const size_t len = (size_t) (hi - lo) & ~(size_t) (kAlign - 1);
      if (len > 0) { insert_free(lo, len); cap = len; }
    }
  }

  /** NULL if n == 0 or if no free block is large enough. */
  void *allocate(size_t n) {
    if (n == 0 || n > cap) return NULL;
    n = (n + (kAlign - 1)) & ~(size_t) (kAlign - 1);

    SizeMap::iterator it = by_size.lower_bound(n);      /* smallest block >= n */
    if (it == by_size.end()) return NULL;

    const uintptr_t start = it->second;
    const size_t    len   = it->first;
    by_size.erase(it);
    by_addr.erase(start);
    if (len > n) insert_free(start + n, len - n);
    used[start] = n;
    return (void *) start;
  }

  /** False if p is not the start of a live allocation. */
  bool deallocate(void *p) {
    AddrMap::iterator u = used.find((uintptr_t) p);
    if (u == used.end()) return false;

    uintptr_t start = u->first;
    size_t    len   = u->second;
    used.erase(u);

    /* Merge with the free block that starts right after this one... */
    AddrMap::iterator next = by_addr.lower_bound(start);
    if (next != by_addr.end() && start + len == next->first) {
      len += next->second;
      erase_free(next);
    }
    /* ...and with the one that ends right before it. */
    AddrMap::iterator prev = by_addr.lower_bound(start);
    if (prev != by_addr.begin()) {
      --prev;
      if (prev->first + prev->second == start) {
        start = prev->first;
        len  += prev->second;
        erase_free(prev);
      }
    }
    insert_free(start, len);
    return true;
  }

  size_t live()         const { return used.size(); }
  size_t capacity()     const { return cap; }
  size_t largest_free() const { return by_size.empty() ? 0 : by_size.rbegin()->first; }

private:
  typedef std::map<uintptr_t, size_t>       AddrMap;   /* start -> length */
  typedef std::multimap<size_t, uintptr_t>  SizeMap;   /* length -> start */

  AddrMap by_addr;     /* free blocks */
  SizeMap by_size;     /* the same free blocks, by size, for best fit */
  AddrMap used;        /* live allocations */
  size_t  cap;

  void insert_free(uintptr_t start, size_t len) {
    by_addr[start] = len;
    by_size.insert(std::make_pair(len, start));
  }

  void erase_free(AddrMap::iterator it) {
    const uintptr_t start = it->first;
    const size_t    len   = it->second;
    std::pair<SizeMap::iterator, SizeMap::iterator> r = by_size.equal_range(len);
    for (SizeMap::iterator s = r.first; s != r.second; ++s) {
      if (s->second == start) { by_size.erase(s); break; }
    }
    by_addr.erase(it);
  }
};

/* ------------------------------------------------------------------------- */

/** For ARMCI_CHECK_POINTERS: the live allocations of every process. */
class LiveTable {
public:
  void add(int proc, uintptr_t base, size_t size) {
    if ((size_t) proc >= per_proc.size()) per_proc.resize((size_t) proc + 1);
    per_proc[(size_t) proc][base] = size;
  }

  void remove(int proc, uintptr_t base) {
    if ((size_t) proc < per_proc.size()) per_proc[(size_t) proc].erase(base);
  }

  bool contains(int proc, uintptr_t p) const {
    if (proc < 0 || (size_t) proc >= per_proc.size()) return false;
    const AddrMap &m = per_proc[(size_t) proc];
    AddrMap::const_iterator it = m.upper_bound(p);      /* first base > p */
    if (it == m.begin()) return false;
    --it;
    return p - it->first < it->second;
  }

private:
  typedef std::map<uintptr_t, size_t> AddrMap;
  std::vector<AddrMap> per_proc;
};

/* ------------------------------------------------------------------------- */

class Pool {
public:
  Pool(gmr_t *m, void *base, size_t size) : mreg(m), slab(base, size) {
#ifdef HAVE_PTHREADS
    pthread_mutex_init(&mtx, NULL);
#endif
  }

  ~Pool() {
#ifdef HAVE_PTHREADS
    pthread_mutex_destroy(&mtx);
#endif
  }

  gmr_t    *mreg;      /* the one window, a gmr_t over ARMCI_GROUP_WORLD */
  SlabPool  slab;
  LiveTable live;      /* used only with ARMCI_CHECK_POINTERS            */

  /* Locks are taken only when threads can really call in concurrently. */
  void lock() {
#ifdef HAVE_PTHREADS
    if (ARMCII_GLOBAL_STATE.thread_level == MPI_THREAD_MULTIPLE) pthread_mutex_lock(&mtx);
#endif
  }
  void unlock() {
#ifdef HAVE_PTHREADS
    if (ARMCII_GLOBAL_STATE.thread_level == MPI_THREAD_MULTIPLE) pthread_mutex_unlock(&mtx);
#endif
  }

private:
#ifdef HAVE_PTHREADS
  pthread_mutex_t mtx;
#endif
};

Pool *pool = NULL;

/** World ranks of the members of group, in group order. */
static std::vector<int> world_ranks(ARMCI_Group *group)
{
  std::vector<int> w((size_t) group->size);
  std::vector<int> g((size_t) group->size);
  for (int i = 0; i < group->size; i++) g[(size_t) i] = i;

  MPI_Group world_group, alloc_group;
  MPI_Comm_group(ARMCI_GROUP_WORLD.comm, &world_group);
  MPI_Comm_group(group->comm, &alloc_group);
  MPI_Group_translate_ranks(alloc_group, group->size, &g[0], world_group, &w[0]);
  MPI_Group_free(&world_group);
  MPI_Group_free(&alloc_group);
  return w;
}

} /* namespace */

/* ------------------------------------------------------------------------- */
/* C interface                                                               */

extern "C" {

void gmr_pool_init(void)
{
  if (strcmp(gmr_registry_name(), "pool") != 0) return;
  ARMCII_Assert(pool == NULL);

  const size_t limit = ARMCII_GLOBAL_STATE.memory_limit;
  ARMCII_Assert(limit > 0);

  void **ptrs = (void **) malloc(sizeof(void *) * (size_t) ARMCI_GROUP_WORLD.size);
  if (ptrs == NULL) ARMCII_Error("gmr pool: out of memory\n");

  /* The pool window.  gmr_create registers it, so gmr_lookup() finds it. */
  gmr_t *m = gmr_create((gmr_size_t) limit, ptrs, &ARMCI_GROUP_WORLD);
  ARMCII_Assert(m != NULL);
  free(ptrs);

  const gmr_slice_t mine = m->slices[ARMCI_GROUP_WORLD.rank];
  void *mem = malloc(sizeof(Pool));
  if (mem == NULL) ARMCII_Error("gmr pool: out of memory\n");
  pool = new (mem) Pool(m, mine.base, (size_t) mine.size);
}

int gmr_pool_finalize(void)
{
  if (pool == NULL) return 0;

  const int leaked = (int) pool->slab.live();
  gmr_t *m = pool->mreg;

  pool->~Pool();
  free(pool);
  pool = NULL;

  gmr_destroy(m, &m->group);
  return leaked;
}

int gmr_pool_active(void)
{
  return pool != NULL;
}

int gmr_pool_malloc(void **base_ptrs, armci_size_t size, ARMCI_Group *group)
{
  ARMCII_Assert(pool != NULL);

  pool->lock();
  void *p = pool->slab.allocate((size_t) size);
  const size_t largest = pool->slab.largest_free();
  pool->unlock();

  if (p == NULL && size > 0) {
    ARMCII_Error("gmr_pool_malloc: the shared memory pool is exhausted: %lu bytes requested, "
                 "largest free block is %lu bytes, ARMCI_SHM_LIMIT is %lu bytes\n",
                 (unsigned long) size, (unsigned long) largest,
                 (unsigned long) ARMCII_GLOBAL_STATE.memory_limit);
  }

  if (ARMCII_GLOBAL_STATE.debug_alloc && size > 0) {
    ARMCII_Bzero(p, size);
  }

  /* Everyone learns everyone's {base, size}.  Processes that allocate nothing
   * contribute {NULL, 0}. */
  gmr_slice_t  mine;
  mine.base = p;
  mine.size = size;
  std::vector<gmr_slice_t> all((size_t) group->size);
  MPI_Allgather(&mine, sizeof(gmr_slice_t), MPI_BYTE,
                &all[0], sizeof(gmr_slice_t), MPI_BYTE, group->comm);

  for (int i = 0; i < group->size; i++) base_ptrs[i] = all[(size_t) i].base;

  if (ARMCII_GLOBAL_STATE.check_pointers) {
    const std::vector<int> w = world_ranks(group);
    pool->lock();
    for (int i = 0; i < group->size; i++) {
      if (all[(size_t) i].size > 0)
        pool->live.add(w[(size_t) i], (uintptr_t) all[(size_t) i].base, (size_t) all[(size_t) i].size);
    }
    pool->unlock();
  }

  return 0;
}

int gmr_pool_free(void *ptr, ARMCI_Group *group)
{
  ARMCII_Assert(pool != NULL);

  /* Nothing may still be in flight to the memory when it is reused, on this
   * process or on any other in the group. */
  gmr_flushall(pool->mreg, 0 /* not local only */);
  MPI_Barrier(group->comm);

  if (ptr != NULL) {
    pool->lock();
    const bool ok = pool->slab.deallocate(ptr);
    pool->unlock();
    if (!ok) ARMCII_Error("gmr_pool_free: invalid shared pointer %p (not a live allocation, or freed twice)\n", ptr);
  }

  if (ARMCII_GLOBAL_STATE.check_pointers) {
    /* Learn which allocations this free retires on the other processes. */
    std::vector<void *> all((size_t) group->size);
    MPI_Allgather(&ptr, sizeof(void *), MPI_BYTE,
                  &all[0], sizeof(void *), MPI_BYTE, group->comm);
    const std::vector<int> w = world_ranks(group);
    pool->lock();
    for (int i = 0; i < group->size; i++) {
      if (all[(size_t) i] != NULL) pool->live.remove(w[(size_t) i], (uintptr_t) all[(size_t) i]);
    }
    pool->unlock();
  }

  return 0;
}

int gmr_pool_valid(void *ptr, int proc)
{
  if (pool == NULL || !ARMCII_GLOBAL_STATE.check_pointers) return 1;
  pool->lock();
  const bool ok = pool->live.contains(proc, (uintptr_t) ptr);
  pool->unlock();
  return ok;
}

} /* extern "C" */
