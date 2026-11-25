obj-m := kr260_postprocess.o

KDIR ?= /lib/modules/$(shell uname -r)/build

.PHONY: module clean
module:
	$(MAKE) -C "$(KDIR)" M="$(CURDIR)" modules

clean:
	$(MAKE) -C "$(KDIR)" M="$(CURDIR)" clean
