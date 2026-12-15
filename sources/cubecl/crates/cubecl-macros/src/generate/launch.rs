use ident_case::RenameRule;
use proc_macro2::TokenStream;
use quote::{ToTokens, format_ident, quote};
use syn::{GenericParam, Generics, Ident, parse_quote};

use crate::{
    parse::{
        kernel::{
            AddressType, ExecutionMode, GenericArg, Launch, anon_lifetime_to_static, strip_ref,
        },
        signature::KernelParam,
    },
    paths::{core_type, prelude_type},
};

impl ToTokens for Launch {
    fn to_tokens(&self, tokens: &mut proc_macro2::TokenStream) {
        let vis = &self.vis;

        let name = &self.func.sig.name;
        let launch = self.launch();
        let launch_unchecked = self.launch_unchecked();
        let prepare = self.prepare();
        let prepare_unchecked = self.prepare_unchecked();
        let launch_prepared = self.launch_prepared();
        let launch_prepared_unchecked = self.launch_prepared_unchecked();
        let aliases = self.create_type_alias();
        let dummy = self.create_dummy_kernel();
        let kernel = self.kernel_definition();
        let harness = self.harness();
        let mut func = self.func.clone();
        func.sig.name = format_ident!("expand");
        let func = func.to_tokens_mut();

        let out = quote! {
            #vis mod #name {
                use super::*;

                #aliases

                #[allow(unused, clippy::all)]
                #func

                #kernel
                #launch
                #launch_unchecked
                #prepare
                #prepare_unchecked
                #launch_prepared
                #launch_prepared_unchecked
                #dummy
                #harness
            }
        };

        if self.args.debug.is_present() {
            let file = syn::parse_file(&out.to_string()).unwrap();
            let tokens = prettyplease::unparse(&file);
            panic!("{tokens}");
        }
        tokens.extend(out);
    }
}

impl Launch {
    fn launch(&self) -> TokenStream {
        if self.args.launch.is_present() {
            let compute_client = prelude_type("Client");
            let cube_count = prelude_type("CubeCount");
            let cube_dim = prelude_type("CubeDim");
            let address_type = prelude_type("AddressType");

            let kernel_doc = format!(
                "Launch the kernel [{}()] on the given runtime",
                self.func.sig.name
            );
            let generics = &self.launch_generics;
            let where_clause = &generics.where_clause;
            let args = self.launch_args();
            let body = self.launch_body(ExecutionMode::Checked);

            let address_type = match self.args.address_type {
                AddressType::Dynamic => quote![__address_type: #address_type,],
                _ => quote![],
            };

            quote! {
                #[allow(clippy::too_many_arguments)]
                #[doc = #kernel_doc]
                pub fn launch #generics(
                    __client: &#compute_client,
                    __cube_count: #cube_count,
                    __cube_dim: #cube_dim,
                    #address_type
                    #(#args),*
                ) #where_clause {
                    #body
                    launcher.launch(__cube_count, __kernel, __client)
                }
            }
        } else {
            TokenStream::new()
        }
    }

    fn launch_unchecked(&self) -> TokenStream {
        if self.args.launch_unchecked.is_present() {
            let compute_client = prelude_type("Client");
            let cube_count = prelude_type("CubeCount");
            let cube_dim = prelude_type("CubeDim");
            let address_type = prelude_type("AddressType");

            let kernel_doc = format!(
                "Launch the kernel [{}()] on the given runtime without bound checks.\n\n\
                 # Safety\n\n\
                 The kernel must not:\n\
                 - Contain any out of bounds reads or writes. Doing so is immediate UB.\n\
                 - Contain any loops that never terminate. These may be optimized away entirely or cause\n\
                   other unpredictable behaviour.",
                self.func.sig.name
            );
            let generics = &self.kernel_generics;
            let where_clause = &generics.where_clause;
            let args = self.launch_args();
            let body = self.launch_body(ExecutionMode::Unchecked);

            let address_type = match self.args.address_type {
                AddressType::Dynamic => quote![__address_type: #address_type,],
                _ => quote![],
            };

            quote! {
                #[allow(clippy::too_many_arguments)]
                #[doc = #kernel_doc]
                pub unsafe fn launch_unchecked #generics(
                    __client: &#compute_client,
                    __cube_count: #cube_count,
                    __cube_dim: #cube_dim,
                    #address_type
                    #(#args),*
                ) #where_clause {
                    #body
                    launcher.launch(__cube_count, __kernel, __client)
                }
            }
        } else {
            TokenStream::new()
        }
    }

    fn prepare(&self) -> TokenStream {
        if self.args.launch.is_present() {
            self.prepare_fn(format_ident!("prepare"), ExecutionMode::Checked)
        } else {
            TokenStream::new()
        }
    }

    fn prepare_unchecked(&self) -> TokenStream {
        if self.args.launch_unchecked.is_present() {
            self.prepare_fn(format_ident!("prepare_unchecked"), ExecutionMode::Unchecked)
        } else {
            TokenStream::new()
        }
    }

    fn prepare_fn(&self, fn_name: Ident, execution_mode: ExecutionMode) -> TokenStream {
        let compute_client = prelude_type("Client");
        let cube_dim = prelude_type("CubeDim");
        let address_type = prelude_type("AddressType");
        let prepared_kernel = prelude_type("PreparedKernel");
        let server_error = prelude_type("ServerError");

        let kernel_doc = format!(
            "Prepare the kernel [{}()] once on the given runtime for repeated prepared launches",
            self.func.sig.name
        );
        let (impl_generics, _, where_clause) = self.kernel_generics.split_for_impl();
        let args = self.launch_args();
        let body = self.launch_body(execution_mode);

        let address_type = match self.args.address_type {
            AddressType::Dynamic => quote![__address_type: #address_type,],
            _ => quote![],
        };

        quote! {
            #[allow(dead_code, clippy::too_many_arguments)]
            #[doc = #kernel_doc]
            pub fn #fn_name #impl_generics(
                __client: &#compute_client,
                __cube_dim: #cube_dim,
                #address_type
                #(#args),*
            ) -> ::core::result::Result<#prepared_kernel, #server_error> #where_clause {
                #body
                launcher.prepare(__kernel, __client)
            }
        }
    }

    fn launch_prepared(&self) -> TokenStream {
        if self.args.launch.is_present() {
            self.launch_prepared_fn(format_ident!("launch_prepared"), ExecutionMode::Checked)
        } else {
            TokenStream::new()
        }
    }

    fn launch_prepared_unchecked(&self) -> TokenStream {
        if self.args.launch_unchecked.is_present() {
            self.launch_prepared_fn(
                format_ident!("launch_prepared_unchecked"),
                ExecutionMode::Unchecked,
            )
        } else {
            TokenStream::new()
        }
    }

    fn launch_prepared_fn(&self, fn_name: Ident, execution_mode: ExecutionMode) -> TokenStream {
        let compute_client = prelude_type("Client");
        let cube_count = prelude_type("CubeCount");
        let prepared_kernel = prelude_type("PreparedKernel");
        let kernel_launcher = prelude_type("KernelLauncher");

        let kernel_doc = format!(
            "Launch a previously prepared [{}()] kernel with fresh runtime arguments.\n\n\
             # Safety\n\n\
             - `__prepared` must have been prepared for this kernel with compatible\n\
               compilation arguments (`CompilationArg` layout, `#[define]` types/sizes,\n\
               aliasing, and `ComptimeOption` presence).\n\
             - For unchecked launches, all unchecked kernel bounds safety requirements apply.",
            self.func.sig.name
        );
        let (impl_generics, _, where_clause) = self.kernel_generics.split_for_impl();
        let kernel_name = self.kernel_name();
        let kernel_generics = self.kernel_call_generics();
        let kernel_generics = kernel_generics.split_for_impl();
        let kernel_generics = kernel_generics.1.as_turbofish();
        let args = self.prepared_launch_args();
        let mappings = self.func.sig.define_mappings();
        let generic_registers =
            self.func
                .analysis
                .register_types(mappings, quote![scope], false, true);
        let registers = self.arg_registers_discard();

        quote! {
            #[allow(dead_code, unused_variables, clippy::too_many_arguments)]
            #[doc = #kernel_doc]
            pub unsafe fn #fn_name #impl_generics(
                __client: &#compute_client,
                __prepared: &#prepared_kernel,
                __cube_count: #cube_count,
                #(#args),*
            ) #where_clause {
                let mut launcher = #kernel_launcher::new_prepared(
                    __prepared.kernel_id().address_type(),
                    __prepared.kernel_id().static_sizes().is_some(),
                );
                launcher.with_scope(|scope| {
                    scope.device_properties(__client.properties_shared());
                    #generic_registers
                });
                #registers
                unsafe {
                    launcher.launch_prepared::<#kernel_name #kernel_generics>(
                        __cube_count,
                        __prepared,
                        #execution_mode,
                        __client,
                    )
                }
            }
        }
    }

    fn launch_body(&self, execution_mode: ExecutionMode) -> TokenStream {
        let kernel_name = self.kernel_name();
        let kernel_generics = self.kernel_call_generics();
        let kernel_generics = kernel_generics.split_for_impl();
        let kernel_generics = kernel_generics.1.as_turbofish();
        let comptime_args = self.comptime_params().map(|it| &it.name);
        let (setup, args) =
            self.launcher_setup(execution_mode, quote![__client.properties_shared()]);

        quote! {
            #setup
            let __kernel = #kernel_name #kernel_generics::new(
                __settings,
                __client.properties_shared(),
                __client.target_properties_shared(),
                #args #(#comptime_args),*
            );
        }
    }

    /// The statements every launch-shaped function opens with: `__settings`,
    /// a `launcher` whose scope has the generic types registered, and one
    /// `comp_arg_*` local per runtime argument. `device_properties` is the
    /// `Arc<DeviceProperties>` expression the scope shares, since the real launch
    /// has a client and the dummy kernel has the properties in hand.
    ///
    /// Returned with the argument list the kernel's constructor takes, so the
    /// registration that produces a kernel's compilation arguments, and with
    /// them its `KernelId`, is written once.
    fn launcher_setup(
        &self,
        execution_mode: ExecutionMode,
        device_properties: TokenStream,
    ) -> (TokenStream, TokenStream) {
        let kernel_launcher = prelude_type("KernelLauncher");

        let mappings = self.func.sig.define_mappings();
        let generic_registers =
            self.func
                .analysis
                .register_types(mappings, quote![scope], false, true);
        let settings = self.configure_settings(execution_mode);
        let (registers, args) = self.arg_registers();

        let setup = quote! {
            #settings

            let mut launcher = #kernel_launcher::new(__settings.clone());
            launcher.with_scope(|scope| {
                scope.device_properties(#device_properties);
                #generic_registers
            });

            #registers
            // Registering the buffers marked the ones small enough for 32-bit byte offsets,
            // and recorded the sizes when `StaticSizes` is enabled; the kernel compiles with
            // both and its id names them.
            __settings.narrow_bindings = launcher.settings.narrow_bindings;
            __settings.static_sizes = launcher.settings.static_sizes.clone();
        };

        (setup, args)
    }

    fn configure_settings(&self, mode: ExecutionMode) -> TokenStream {
        let kernel_settings = prelude_type("KernelSettings");
        let addr_ty = prelude_type("AddressType");
        let float_contraction = prelude_type("FloatContraction");
        let current_fp = prelude_type("current_fp_compilation");
        let address_type = match self.args.address_type {
            AddressType::U32 => quote![#addr_ty::U32],
            AddressType::U64 => quote![#addr_ty::U64],
            AddressType::Dynamic => quote![__address_type],
        };

        quote! {
            let mut __settings = #kernel_settings::new(__cube_dim.into(), #mode, #address_type);
            let __fp = #current_fp();
            if __fp.contraction == Some(false) {
                __settings.float_contraction = #float_contraction::Off;
            }
            __settings.precise_division = __fp.precise_division;
        }
    }

    fn create_type_alias(&self) -> TokenStream {
        let mut aliases = quote! {};
        if !self.func.args.explicit_define.is_present() {
            for (name, GenericArg { expand_ty, .. }) in self.func.analysis.map.iter() {
                aliases.extend(quote! {
                    /// Type to be used as a generic for launch kernel argument.
                    pub type #name = #expand_ty;
                });
            }
        }

        aliases
    }
    fn create_dummy_kernel(&self) -> TokenStream {
        if self.args.create_dummy_kernel.is_present() {
            let cube_count = prelude_type("CubeCount");
            let cube_dim = prelude_type("CubeDim");
            let address_type = prelude_type("AddressType");

            let kernel_doc = format!(
                "Launch the kernel [{}()] on the given runtime",
                self.func.sig.name
            );
            let device_properties = prelude_type("DeviceProperties");
            let target_properties = prelude_type("TargetProperties");
            let private = core_type("__private");
            let generics = &self.kernel_generics;
            let (_, generic_names, where_clause) = self.kernel_generics.split_for_impl();

            let kernel_name = self.kernel_name();
            let comptime_args = self.launch_args();
            let comptime_names = self.comptime_params().map(|it| &it.name);
            let (setup, args) =
                self.launcher_setup(ExecutionMode::Checked, quote![__device_properties.clone()]);

            let address_type = match self.args.address_type {
                AddressType::Dynamic => quote![__address_type: #address_type,],
                _ => quote![],
            };

            quote! {
                #[allow(clippy::too_many_arguments)]
                #[doc = #kernel_doc]
                pub fn create_dummy_kernel #generics(
                    __device_properties: #private::Arc<#device_properties>,
                    __target_properties: #private::Arc<#target_properties>,
                    __cube_count: #cube_count,
                    __cube_dim: #cube_dim,
                    #address_type
                    #(#comptime_args),*
                ) -> #kernel_name #generic_names #where_clause {
                    // The same registration a launch does, so the kernel's
                    // compilation arguments, and with them its id, come out
                    // identical. The launcher has nothing to launch here, so
                    // it is discarded rather than dropped: see
                    // `KernelLauncher::discard`.
                    #setup
                    launcher.discard();

                    #kernel_name::new(__settings, __device_properties, __target_properties, #args #(#comptime_names),*)
                }
            }
        } else {
            TokenStream::new()
        }
    }

    pub fn runtime_params(&self) -> impl Iterator<Item = &KernelParam> {
        self.func.sig.runtime_params()
    }

    fn launch_args(&self) -> Vec<KernelParam> {
        let mut args = self.func.sig.parameters.clone();
        let runtime_arg = core_type("RuntimeArg");
        for arg in args.iter_mut().filter(|it| !it.is_const) {
            let ty = strip_ref(arg.ty.clone());
            let ty = anon_lifetime_to_static(ty);
            arg.normalized_ty = parse_quote![#runtime_arg<#ty>];
            arg.mutability = None;
        }
        args
    }

    fn prepared_launch_args(&self) -> Vec<KernelParam> {
        self.launch_args()
            .into_iter()
            .filter(|it| !it.is_const || !it.defines.is_empty())
            .collect()
    }

    pub fn kernel_name(&self) -> Ident {
        let kernel_name = RenameRule::PascalCase.apply_to_field(self.func.sig.name.to_string());
        format_ident!("{kernel_name}")
    }

    pub fn kernel_call_generics(&self) -> Generics {
        let mut generics = self.kernel_generics.clone();
        generics.params = generics
            .params
            .into_iter()
            .filter(|it| !matches!(it, GenericParam::Lifetime(..)))
            .collect();
        generics
    }

    pub fn comptime_params(&self) -> impl Iterator<Item = &KernelParam> {
        self.func
            .sig
            .parameters
            .iter()
            .filter(|param| param.is_const)
    }
}
