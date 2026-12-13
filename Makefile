BATCH_N        ?= 511
INV_CHUNK      ?= 16
WORKGROUP_SIZE ?= 128
SHMEM_BWD      ?= 0

GLSLC    ?= glslc
CC       ?= cc
DEFS      = -DBATCH_N=$(BATCH_N) -DINV_CHUNK=$(INV_CHUNK) -DWORKGROUP_SIZE=$(WORKGROUP_SIZE) -DSHMEM_BWD=$(SHMEM_BWD)
CFLAGS   ?= -O3 -march=native -Wall -Wextra $(DEFS)
SPVFLAGS  = --target-env=vulkan1.2 -O $(DEFS)

all: fwd.spv inv.spv step.spv bwd.spv vk-onion-miner

fwd.spv: miner_v14.comp
	$(GLSLC) $(SPVFLAGS) -DSTAGE_FWD $< -o $@

inv.spv: miner_v14.comp
	$(GLSLC) $(SPVFLAGS) -DSTAGE_INV $< -o $@

step.spv: miner_v14.comp
	$(GLSLC) $(SPVFLAGS) -DSTAGE_STEP $< -o $@

bwd.spv: miner_v14.comp
	$(GLSLC) $(SPVFLAGS) -DSTAGE_BWD $< -o $@

vk-onion-miner: main.c
	$(CC) $(CFLAGS) $< -o $@ -lvulkan

test: all
	./vk-onion-miner test 8192 1

clean:
	rm -f fwd.spv inv.spv step.spv bwd.spv vk-onion-miner

.PHONY: all test clean
