#include "roai.h"
#include <string.h>
// Deliberate inert extension point. Generated text never reaches hardware.
// Replace with a separately verified transport, explicit user-command allowlist,
// watchdog, independent stop mechanism and bounded motor speeds.
int roio_command(const char*cmd,char*reply,size_t cap){
    if(!strcmp(cmd,"status"))snprintf(reply,cap,"RoIO: not connected (transport not implemented).");
    else snprintf(reply,cap,"RoIO disabled. No hardware commands were sent.");
    return 0;
}
