/*
** +---------------------------------------------------------------------+
** | (c) 2026 Mario Sieg <mario.sieg.64@gmail.com>                       |
** | Licensed under the Apache License, Version 2.0                      |
** |                                                                     |
** | Website : https://mariosieg.com                                     |
** | GitHub  : https://github.com/MarioSieg                              |
** | License : https://www.apache.org/licenses/LICENSE-2.0               |
** +---------------------------------------------------------------------+
*/

#include "mag_comm_wire_protocol.h"
#include "mag_comm_rdvz_tcp.h"
#include "mag_tcp_socket.h"
#include "mag_threadlib.h"
#include "mag_alloc.h"
#include "mag_rc.h"

#include <errno.h>


