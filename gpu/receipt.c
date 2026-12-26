/* GTK3 receipts for the blank, isolated window created by this assistant.
 * Reports only top-level menu selections and activated buttons. */
#define _POSIX_C_SOURCE 200809L
#include <libintl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef void *Obj;
typedef uintptr_t GType;
typedef int (*Observer)(Obj, unsigned, Obj, Obj);
extern GType gtk_button_get_type(void);
extern GType gtk_menu_item_get_type(void);
extern GType gtk_menu_bar_get_type(void);
extern Obj g_type_class_ref(GType);
extern unsigned g_signal_lookup(const char *, GType);
extern unsigned long g_signal_add_emission_hook(unsigned, unsigned, Observer, Obj, Obj);
extern Obj g_value_get_object(Obj);
extern int g_type_check_instance_is_a(Obj, GType);
extern Obj gtk_widget_get_parent(Obj);
extern Obj gtk_widget_get_accessible(Obj);
extern Obj gtk_menu_item_get_submenu(Obj);
extern const char *atk_object_get_name(Obj);

static int fd = -1;
static int observe(Obj ignored, unsigned n, Obj values, Obj context) {
    if (!n || fd < 0) return 1;
    Obj widget = g_value_get_object(values);
    if (!widget) return 1;
    const char *kind = (const char *)context;
    if (strcmp(kind, "menu") == 0) {
        Obj parent = gtk_widget_get_parent(widget);
        if (!parent || !gtk_menu_item_get_submenu(widget) ||
            !g_type_check_instance_is_a(parent, gtk_menu_bar_get_type())) return 1;
    }
    Obj accessible = gtk_widget_get_accessible(widget);
    const char *name = accessible ? atk_object_get_name(accessible) : NULL;
    if (name && !strchr(name, '\n')) dprintf(fd, "%s\t%.360s\n", kind, name);
    return 1;
}

static void watch(const char *signal, GType type, char *kind) {
    g_type_class_ref(type);
    unsigned id = g_signal_lookup(signal, type);
    if (id) g_signal_add_emission_hook(id, 0, observe, kind, NULL);
}

void gtk_module_init(int *argc, char ***argv) {
    const char *path = getenv("SKY_TRANSLATIONS");
    const char *out = getenv("SKY_RECEIPT_FD");
    if (!out || !getenv("DISPLAY")) return;
    fd = atoi(out);
    if (path) {
        const char *names[] = {"mousepad","xarchiver","engrampa","gucharmap","mate-calc","gtk30",NULL};
        for (int i = 0; names[i]; ++i) bindtextdomain(names[i], path);
    }
    watch("select", gtk_menu_item_get_type(), "menu");
    watch("clicked", gtk_button_get_type(), "button");
}
