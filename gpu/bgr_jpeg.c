/* JPEG compression of a bounded rectangular capture on the lab's private Xvfb.
   Only the owner process selects a display, with an explicit MIT-MAGIC-COOKIE. */
#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <setjmp.h>
#include <jpeglib.h>
#if __has_include(<X11/Xlib.h>)
#include <X11/Xlib.h>
#include <X11/Xutil.h>
typedef XImage ImagePrefix;
#else
/* Xlib ABI for a minimal Linux installation with libX11 but no development package. */
typedef void Display;
typedef unsigned long Window;
typedef struct {
    int width, height, xoffset, format;
    char *data;
    int byte_order, bitmap_unit, bitmap_bit_order, bitmap_pad;
    int depth, bytes_per_line, bits_per_pixel;
    unsigned long red_mask, green_mask, blue_mask;
} ImagePrefix;
extern Display *XOpenDisplay(const char *);
extern int XCloseDisplay(Display *);
extern Window XDefaultRootWindow(Display *);
extern ImagePrefix *XGetImage(Display *,Window,int,int,unsigned int,unsigned int,unsigned long,int);
extern int XDestroyImage(ImagePrefix *);
#endif
struct err_ctx {
    struct jpeg_error_mgr pub;
    jmp_buf jump;
};

static void handle_error(j_common_ptr ptr) {
    longjmp(((struct err_ctx *)ptr->err)->jump, 1);
}

static int encode(ImagePrefix *img,int quality,unsigned char **buf,unsigned long *len) {
    struct jpeg_compress_struct info = {0};
    struct err_ctx err;
    info.err=jpeg_std_error(&err.pub);
    err.pub.error_exit=handle_error;
    if(setjmp(err.jump)) {
        jpeg_destroy_compress(&info);
        return 0;
    }
    jpeg_create_compress(&info);
    jpeg_mem_dest(&info,buf,len);
    info.image_width=img->width;
    info.image_height=img->height;
    info.input_components=4;
    info.in_color_space=JCS_EXT_BGRX;
    jpeg_set_defaults(&info);
    jpeg_set_quality(&info,quality,TRUE);
    jpeg_start_compress(&info,TRUE);
    while(info.next_scanline<info.image_height) {
        JSAMPROW p=(JSAMPROW)img->data+info.next_scanline*img->bytes_per_line;
        jpeg_write_scanlines(&info,&p,1);
    }
    jpeg_finish_compress(&info);
    jpeg_destroy_compress(&info);
    return 1;
}

int frame(Display *d,int x,int y,int width,int height,int quality,unsigned char **buf,unsigned long *size) {
    if(!d||!buf||!size||x<0||y<0||width<32||height<32||width>1500||height>1200
        ||x>1500-width||y>1200-height||quality<50||quality>98) return 0;
    *buf=NULL;
    *size=0;
    ImagePrefix *im=XGetImage(d,XDefaultRootWindow(d),x,y,width,height,0xffffffUL,2);
    if(!im) return 0;
    int valid=im->width==width && im->height==height && im->depth==24 &&
        im->bits_per_pixel==32 && im->byte_order==0 && im->bytes_per_line>=width*4 &&
        im->red_mask==0xff0000 && im->green_mask==0xff00 && im->blue_mask==0xff;
    int ok=valid && encode(im,quality,buf,size);
    XDestroyImage(im);
    if(!ok) {
        free(*buf);
        *buf=NULL;
        *size=0;
    }
    return ok;
}
void release(void *buf) {free(buf);}
