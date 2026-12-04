"""
fremor CLI entry point: ``fremor``
==================================

All ``fremor <command>`` call routines start here.

each ``fremor <command>`` has it's own, similarly named python function.
"""

import logging
import sys

import click
import yaml as pyyaml

from . import __version__ as version, FORMAT, DDEBUG_LEVEL_NUM
from .cmor_finder import cmor_find_subtool, make_simple_varlist
from .cmor_mixer import cmor_run_subtool
from .cmor_yamler import cmor_yaml_subtool
from .cmor_resolver import resolve_fremor_yaml
from .cmor_config import cmor_config_subtool
from .cmor_check import cmor_check_subtool
from .cmor_map import cmor_map_subtool
from .cmor_init import cmor_init_subtool
from .cmor_stage import cmor_stage_subtool
from .cmor_archive import ( cmor_archive_list_subtool, cmor_archive_move_subtool, datasets_report,
                            format_datasets )

fre_logger = logging.getLogger(__name__)


# // -----------------------------------------------------------------------------------------------
# // -----------------------------------------------------------------------------------------------
# // -----------------------------------------------------------------------------------------------


# Define the global flags that commonly get misplaced
# these flags CANNOT be used by any sub-commands. do not overload them!
MISPLACED_GLOBAL_FLAGS = {'-v', '--verbose', '-q', '--quiet', '-l', '--log-file', '--log_file'}
class FremorCommand(click.Command):
    """
    Custom command class to catch misplaced global flags
    and provide a user-friendly error message.
    """
    def make_context(self, info_name, args, parent=None, **extra):
        """Create a command context and explain misplaced global flags."""
        try:
            return super().make_context(info_name, args, parent=parent, **extra)
        except click.NoSuchOption as e:
            if e.option_name in MISPLACED_GLOBAL_FLAGS:
                # Provide the clear, specific error message requested in #219
                click.secho(
                    f'Error: The "{e.option_name}" flag is in the wrong spot. '
                    f'Global flags must be placed before the command (e.g., `fremor {e.option_name} {info_name}`).',
                    fg='red', err=True
                )
                sys.exit(2)
            raise # Re-raise if it's a genuinely unknown flag

class FremorGroup(click.Group):
    """Main group that automatically uses FremorCommand for all subcommands."""
    def command(self, *args, **kwargs):
        """Register a subcommand that uses FremorCommand by default."""
        kwargs.setdefault('cls', FremorCommand)
        return super().command(*args, **kwargs)



# // -----------------------------------------------------------------------------------------------
# // -----------------------------------------------------------------------------------------------
# // -----------------------------------------------------------------------------------------------





OPT_VAR_NAME_HELP='optional, specify a variable name to specifically process only filenames ' + \
                  'matching that variable name. I.e., this string help target local_vars, not ' + \
                  'target_vars.'
VARLIST_HELP='path pointing to a json file containing directory of key/value pairs. ' + \
             'the keys are the modeler\'s variable names used in the filename and ' + \
             'expected as the variable name within the targeted files. the values ' + \
             'pointed to by those keys are strings representing the corresponding ' + \
             'MIP table variable name. the key and value are often the same, ' + \
             'but it is not required.'
RUN_STRICT_HELP='exit when a cmor_run_subtool call throws an exception'
RUN_ONE_HELP='process only one file, then exit. mostly for debugging and isolating issues.'
DRY_RUN_HELP='don\'t call the cmor_mixer subtool, just printout what would be called and move on until natural exit'
START_YEAR_HELP = 'string representing the minimum calendar year CMOR should start processing for. ' + \
                  'currently, only YYYY format is supported.'
STOP_YEAR_HELP = 'string representing the maximum calendar year CMOR should stop processing for. ' + \
                  'currently, only YYYY format is supported.'
CONTINUE_HELP='skip input files whose CMORized output already exists under the output directory, ' + \
              'and only process the missing ones. an output counts as existing when a non-empty file ' + \
              'for the same variable (and CMIP7 brand) covers the same years as the input file.'
ARCHIVE_DIR_HELP='Archive directory. Default: the CMOR yaml\'s directories.archive_dir (with -y), ' + \
                 'which this overrides.'
EXISTING_DIR_HELP='with --continue, also look for existing output in this directory, e.g. an archive the ' + \
                  'outputs were moved to. may be given more than once. since such a directory may hold other ' + \
                  'experiments\' outputs too, only files named with this experiment\'s source_id, experiment_id, ' + \
                  'variant label (and, for CMIP7, frequency) count. the yaml\'s directories.archive_dir, ' + \
                  'if set, is always searched with --continue.'
VARLIST_STRICT_MODE_HELP='if indicated, and given a table and variable names found in filenames, if none of the ' + \
                         'found variable names are in the table (sans brand if cmip7), do not write the list.'
CONFIG_CHECK_FREQ_HELP='only map a variable to a MIP table when the actual frequency of its pp files matches ' + \
                       'the table. the frequency is read from the first file\'s time axis spacing, its ' + \
                       'climatology attribute and the variable\'s cell_methods (time: point vs mean), and ' + \
                       'compared with the table entry\'s frequency (CMIP6) and time dimension (CMIP6 and ' + \
                       'CMIP7). opens one file per candidate variable, so offline files are recalled.'

@click.version_option(
    package_name = 'fremor',
    version = version
)
@click.group(
    help = click.style(
        'fremor is the main CLI for fremor. it houses the cmor subcommands.',
        fg = 'cyan'),
    cls=FremorGroup,
)
@click.option( '-v', '--verbose',
               default = 0,
               required = False,
               count = True,
               type = click.IntRange(0, 3, clamp=True),
               help = 'Increment logging verbosity from default (logging.WARNING) to logging.INFO. ' + \
                      'use -vv for logging.DEBUG and -vvv for logging.DDEBUG. ' + \
                      'will be overridden by -q/--quiet' )
@click.option( '-q', '--quiet',
               default = False,
               required = False,
               is_flag = True,
               type = bool,
               help = 'Set logging verbosity from default (logging.WARNING) to logging.ERROR, printing ' + \
                      'less output to screen. overrides -v[v]/--verbose' )
@click.option( '-l', '--log-file', '--log_file',
               default = None,
               required = False,
               type = str,
               help = 'Path to log file for all fremor calls, the output to screen will still print with the ' + \
                      'path specified. If the log file already exists, it is appended to.' )
def fremor(verbose = 0, quiet = False, log_file = None):
    """
    entry point function to subgroup functions, setting global verbosity/logging formats that all
    other routines will utilize
    """
    log_level = logging.WARNING # default
    if verbose == 1:
        log_level = logging.INFO # -v, more verbose than default
    elif verbose == 2:
        log_level = logging.DEBUG # -vv most verbose
    elif verbose >= 3:
        log_level = DDEBUG_LEVEL_NUM # -vvv deepest debug

    if quiet:
        log_level = logging.ERROR # least verbose

    base_fre_logger=fre_logger.parent
    base_fre_logger.setLevel(level = log_level)
    fre_logger.debug('root fre_logger level set')

    # check if log_file arg was used
    if log_file is not None:
        fre_logger.debug('creating fre_file_handler for fre_logger')
        fre_file_handler=logging.FileHandler(log_file,
                                             mode='a',encoding='utf-8',
                                             delay=False)

        fre_logger.debug('setting fre_file_handler logging format:')
        fre_log_file_formatter=logging.Formatter(fmt=FORMAT)
        fre_file_handler.setFormatter(fre_log_file_formatter)

        base_fre_logger.addHandler(fre_file_handler)
        # first message that will appear in the log file if used
        fre_logger.info('fre_file_handler added to base_fre_logger')

    fre_logger.debug('click entry-point function call done.')


@fremor.command()
@click.option('-y', '--yamlfile', type = str,
              help = 'YAML file to be used for parsing',
              required = True )
@click.option('--run-strict', '--run_strict', is_flag = True, default = False,
              help=RUN_STRICT_HELP,
              required = False)
@click.option('--run-one', '--run_one', is_flag = True, default = False,
              help=RUN_ONE_HELP,
              required = False)
@click.option('--dry-run', '--dry_run', is_flag = True, default = False,
              help=DRY_RUN_HELP,
              required = False)
@click.option('--start', type=str, default=None,
              help = START_YEAR_HELP,
              required = False)
@click.option('--stop', type=str, default=None,
              help = STOP_YEAR_HELP,
              required = False)
@click.option('--print_cli_call/--no_print_cli_call', '--print-cli-call/--no-print-cli-call', default=True,
              help = 'In dry-run mode, print the equivalent CLI invocation (default) '
                     'or the Python cmor_run_subtool() call.',
              required = False)
@click.option('--continue', 'continue_mode', is_flag = True, default = False,
              help = CONTINUE_HELP,
              required = False)
@click.option('--existing-dir', '--existing_dir', 'existing_dirs', type=str, multiple=True,
              help = EXISTING_DIR_HELP,
              required = False)
def yaml(yamlfile, run_strict, run_one, dry_run, start, stop, print_cli_call, continue_mode, existing_dirs): # pylint: disable=too-many-arguments, too-many-positional-arguments
    """Process a self-contained CMOR YAML file and run the requested CMORization steps."""
    if existing_dirs and not continue_mode:
        raise click.UsageError('--existing-dir needs --continue')
    cmor_yaml_subtool(
        yamlfile = yamlfile,
        run_strict_mode = run_strict,
        run_one_mode = run_one,
        dry_run_mode = dry_run,
        start = start,
        stop = stop,
        print_cli_call = print_cli_call,
        skip_existing = continue_mode,
        existing_dirs = list(existing_dirs) or None
    )


@fremor.command()
@click.option('-y', '--yamlfile', type=str, required=True,
              help='Self-contained CMOR YAML file whose mapped input files should be staged.')
@click.option('--start', type=str, default=None, help=START_YEAR_HELP)
@click.option('--stop', type=str, default=None, help=STOP_YEAR_HELP)
@click.option('--dmget-bin', '--dmget_bin', type=str, default='dmget', show_default=True,
              help='dmget executable name or path.')
@click.option('--dry-run', '--dry_run', is_flag=True, default=False,
              help='List the selected files without invoking dmget.')
@click.option('--continue', 'continue_mode', is_flag=True, default=False,
              help='leave out the input files `fremor yaml --continue` would skip, those whose CMORized '
                   'output already exists. a CMIP7 variable with several brands in its table is always '
                   'staged, since telling its brand means reading the file.')
@click.option('--existing-dir', '--existing_dir', 'existing_dirs', type=str, multiple=True,
              help=EXISTING_DIR_HELP)
@click.pass_context
def stage(ctx, yamlfile, start, stop, dmget_bin, dry_run, continue_mode, existing_dirs): # pylint: disable=too-many-arguments, too-many-positional-arguments
    """Stage all mapped archive inputs for a YAML-driven run in one dmget batch."""
    if existing_dirs and not continue_mode:
        raise click.UsageError('--existing-dir needs --continue')
    input_files = cmor_stage_subtool(
        yamlfile=yamlfile,
        start=start,
        stop=stop,
        dmget_bin=dmget_bin,
        dry_run=dry_run,
        log_file=ctx.find_root().params.get('log_file'),
        skip_existing=continue_mode,
        existing_dirs=list(existing_dirs) or None,
    )
    if dry_run:
        for input_file in input_files:
            click.echo(input_file)
        click.echo(f'Would stage {len(input_files)} files in one dmget batch.')
    else:
        click.echo(f'Staged {len(input_files)} files in one dmget batch.')


@fremor.group()
def archive():
    """Move CMORized output into an archive directory, and list the datasets it holds."""


@archive.command('move')
@click.option('-a', '--archive-dir', '--archive_dir', 'archive_dir', type=str, default=None,
              help=ARCHIVE_DIR_HELP)
@click.option('-y', '--yamlfile', type=str, default=None,
              help='Self-contained CMOR YAML file whose outdir to archive. fremor yaml writes '
                   '<outdir>/<component>/<table>/<CMIP dirs>/, so those first two levels are dropped.')
@click.option('--outdir', type=str, default=None,
              help='CMOR output directory to archive instead, e.g. fremor run\'s. Nothing above its '
                   'CMIP directories is dropped unless --levels says so.')
@click.option('--levels', type=click.IntRange(min=0), default=None,
              help='Leading directory levels below the output directory to drop, so only the CMIP '
                   'directory structure remains. Default: 2 with -y, 0 with --outdir.')
@click.option('--overwritten-list', '--overwritten_list', type=str, default=None,
              help='Write the archive files that were replaced to this file, one per line.')
@click.option('--dry-run', '--dry_run', is_flag=True, default=False,
              help='Only print what would be moved where.')
def archive_move(archive_dir, yamlfile, outdir, levels, overwritten_list, dry_run): # pylint: disable=too-many-arguments, too-many-positional-arguments
    """
    Move the CMORized files of an output directory into the archive (-a, or the yaml's
    directories.archive_dir), keeping their CMIP directory structure. Files already in the archive are replaced. Every file is checked
    before anything is moved; two files bound for the same archive path stop the move. Across
    filesystems a file is copied under a hidden partial name and renamed once complete. Files
    in CMOR_tmp, and empty files, stay; the empty directories left behind are removed.
    """
    if (yamlfile is None) == (outdir is None):
        raise click.UsageError('give exactly one of -y/--yamlfile and --outdir')
    try:
        result = cmor_archive_move_subtool(archive_dir, yamlfile=yamlfile, outdir=outdir, levels=levels,
                                           overwritten_list=overwritten_list, dry_run=dry_run)
    except (FileNotFoundError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    if dry_run:
        overwritten = set(result.overwritten)
        for src, dest in result.moved:
            click.echo(f'{src} -> {dest}{"  (overwrites)" if dest in overwritten else ""}')
        click.echo(f'Would archive {len(result.moved)} files to {result.archive_dir}, '
                   f'overwriting {len(result.overwritten)}.')
    else:
        click.echo(f'Archived {len(result.moved)} files to {result.archive_dir}, '
                   f'overwrote {len(result.overwritten)}.')


@archive.command('list')
@click.option('-a', '--archive-dir', '--archive_dir', 'archive_dir', type=str, default=None,
              help=ARCHIVE_DIR_HELP)
@click.option('-y', '--yamlfile', type=str, default=None,
              help='Only list the datasets of this CMOR yaml\'s experiment and ensemble member: those '
                   'named with its experiment config\'s source_id, experiment_id and variant label.')
@click.option('--variable', 'variables', type=str, multiple=True,
              help='Only list datasets of this variable_id. May be given more than once.')
@click.option('--json', 'json_output', is_flag=True, default=False,
              help='Print the datasets as JSON instead of a text table.')
@click.option('-o', '--output_report', '--output-report', type=str, default=None,
              help='Also write the datasets as JSON to this file.')
def archive_list(archive_dir, yamlfile, variables, json_output, output_report):
    """
    List the datasets in the archive (-a, or the yaml's directories.archive_dir): its files grouped by directory and by filename up to
    the date range, each with its years, file count, size and the years missing between its
    chunks. Reads directory listings only, so files on tape are not recalled.
    """
    try:
        archive_dir, datasets, identity = cmor_archive_list_subtool(archive_dir, yamlfile=yamlfile,
                                                                    variables=variables)
    except (FileNotFoundError, ValueError, KeyError) as exc:
        raise click.ClickException(str(exc)) from exc
    report = datasets_report(datasets, archive_dir, identity)
    if output_report is not None:
        with open(output_report, 'w', encoding='utf-8') as handle:
            handle.write(report + '\n')
    click.echo(report if json_output else format_datasets(datasets, archive_dir))


@fremor.command()
@click.option('-y', '--yamlfile', type=str,
              help='Model YAML file to resolve',
              required=True)
@click.option('-e', '--experiment', type=str,
              help='Experiment name to resolve',
              required=True)
@click.option('-o', '--output', type=str, default=None,
              help='Optional output file for the resolved YAML',
              required=False)
def resolve(yamlfile, experiment, output):
    """Resolve one model-YAML experiment into a combined YAML document for inspection."""
    resolved_yaml = resolve_fremor_yaml(
        yamlfile=yamlfile,
        experiment=experiment,
        output=output,
    )
    if output is None:
        click.echo(pyyaml.safe_dump(resolved_yaml, sort_keys=False))


@fremor.command()
@click.option('--varlist', type = str,
              help=VARLIST_HELP,
              required=False)
@click.option('-r', '--table-config-dir', '--table_config_dir', type = str,
              help='directory holding MIP tables to search for variables in var list',
              required=True)
@click.option('--opt-var-name', '--opt_var_name', type = str,
              help=OPT_VAR_NAME_HELP,
              required=False)
def find(varlist, table_config_dir, opt_var_name):
    """
    loop over json table files in config_dir and show which tables contain variables in var list/
    the tool will also print what that table entry is expecting of that variable as well. if given
    an opt_var_name in addition to varlist, only that variable name will be printed out.
    accepts 3 arguments, two of the three required.
    """
    cmor_find_subtool(
        json_var_list = varlist,
        json_table_config_dir = table_config_dir,
        opt_var_name = opt_var_name
    )


@fremor.command()
@click.option('-d', '--indir', type = str,
              help='directory containing netCDF files. keys specified in json_var_list are local ' + \
                   'variable names used for targeting specific files in this directory. Or, to ' + \
                   'CMORize time-invariant (fx) variables, a FRE static file ' + \
                   '<pp_dir>/<component>/<component>.static.nc holding all of them',
              required=True)
@click.option('--varlist', type = str,
              help=VARLIST_HELP + ' Required unless --opt-var-name is provided; if omitted, '
                                  '--opt-var-name is used as both the input and MIP variable name.',
              required=False)
@click.option('-r', '--table-config', '--table_config', type = str,
              help='json file containing CMIP-compliant per-variable/metadata for specific ' + \
                   'MIP table. The MIP table can generally be identified by the specific ' + \
                   'filename (e.g. \'Omon\')',
              required=True)
@click.option('-p', '--exp-config', '--exp_config', type = str,
              help='json file containing metadata dictionary for CMORization. this metadata is ' + \
                   'effectively appended to the final output file\'s header',
              required=True)
@click.option('-o', '--outdir', type = str,
              help='directory root that will contain the full output and output directory ' + \
                   'structure generated by the cmor module upon request.',
              required=True)
@click.option('--run-one', '--run_one', is_flag = True, default = False,
              help=RUN_ONE_HELP,
              required = False)
@click.option('--opt-var-name', '--opt_var_name', type = str, default = None,
              help='Variable to process. With --varlist, selects a local variable and preserves '
                   'its MIP mapping. Without --varlist, the name is used for both.',
              required=False)
@click.option('-g', '--grid-label', '--grid_label', type = str, default = None,
              help = 'label representing grid type of input data, e.g. gn for native or gr for regridded, ' + \
                     'replaces the grid_label field in the CMOR experiment configuration file. The label must ' + \
                     'be one of the entries in the MIP controlled-vocab file.',
              required = False)
@click.option('--grid-desc', '--grid_desc', type = str, default = None,
              help = 'description of grid indicated by grid label, replaces the grid field in the CMOR ' + \
                     'experiment configuration file.',
              required = False)
@click.option('--nom-res', '--nom_res', type = str, default = None,
              help = 'nominal resolution indicated by grid and/or grid label, replaces the nominal_resolution, ' + \
                     'replaces the grid field in the CMOR experiment configuration file. The entered string ' + \
                     'must be one of the entries in the MIP controlled-vocab file.',
              required = False)
@click.option('--start', type=str, default=None,
              help = START_YEAR_HELP,
              required = False)
@click.option('--stop', type=str, default=None,
              help = STOP_YEAR_HELP,
              required = False)
@click.option('--calendar', type=str, default=None,
              help = 'calendar type, e.g. 360_day, noleap, gregorian... etc',
              required = False)
@click.option('--freq', type=str, default=None,
              help = 'frequency of the input data, e.g. monthly, daily. For CMIP7, whose tables carry no ' + \
                     'frequency, it sets the frequency CMOR expects. If not given, the frequency in the ' + \
                     'experiment configuration file is used.',
              required = False)
@click.option('--ocean-statics-file', type=str, default=None,
              help='Tripolar ocean statics file to use instead of the default archived gold file.')
@click.option('--ocean-statics-dir', type=str, default=None,
              help='Scratch root for cached tripolar ocean statics. Default: /net2/<user>.')
def run(indir, varlist, table_config, exp_config, outdir, run_one, opt_var_name,
        grid_label, grid_desc, nom_res, start, stop, calendar, freq,
        ocean_statics_file, ocean_statics_dir):
    """
    Rewrite climate model output files with CMIP-compliant metadata for down-stream publishing
    """
    if varlist is None and not opt_var_name:
        raise click.UsageError('either --varlist or --opt-var-name must be provided')

    cmor_run_subtool(
        indir = indir,
        json_var_list = varlist,
        json_table_config = table_config,
        json_exp_config = exp_config,
        outdir = outdir,
        run_one_mode = run_one,
        opt_var_name = opt_var_name,
        grid = grid_desc,
        grid_label = grid_label,
        nom_res = nom_res,
        start = start,
        stop = stop,
        calendar_type = calendar,
        freq = freq,
        ocean_statics_file = ocean_statics_file,
        ocean_statics_dir = ocean_statics_dir
    )


@fremor.command('varlist')
@click.option('-d', '--dir-targ', '--dir_targ', type=str, required=True,
              help='Target directory')
@click.option('--strict_mode', is_flag = True, default = False,
              help=VARLIST_STRICT_MODE_HELP,
              required=False)
@click.option('-o', '--output-variable-list', '--output_variable_list', type=str, required=True,
              help='Output variable list file')
@click.option('-t', '--mip-table', '--mip_table', type=str, required=False, default=None,
              help='Target MIP table for making variable list')
def varlist_(dir_targ, strict_mode, output_variable_list, mip_table):
    """
    Create a simple variable list from netCDF files in the target directory.
    """
    make_simple_varlist(dir_targ = dir_targ,
                        return_none_if_no_mip_vars= strict_mode,
                        output_variable_list = output_variable_list,
                        json_mip_table = mip_table)


@fremor.command()
@click.option('-p', '--pp-dir', '--pp_dir', type=str, required=True,
              help='Root post-processing directory containing per-component subdirectories.')
@click.option('-t', '--mip-tables-dir', '--mip_tables_dir', type=str, required=True,
              help='Directory containing MIP table JSON files.')
@click.option('-m', '--mip-era', '--mip_era', type=str, default=None,
              help='MIP era identifier, e.g. cmip6, cmip6plus, or cmip7. If omitted, inferred '
                   'from the MIP table filenames.')
@click.option('-e', '--exp-config', '--exp_config', type=str, required=True,
              help='Path to JSON experiment/input configuration file expected by CMOR.')
@click.option('-o', '--output-yaml', '--output_yaml', type=str, required=True,
              help='Path for the output CMOR YAML configuration file.')
@click.option('-d', '--output-dir', '--output_dir', type=str, required=True,
              help='Root output directory for CMORized data.')
@click.option('--varlist-dir','--varlist_dir', type=str, required=True,
              help='Directory in which per-component variable list JSON files are written.')
@click.option('-g', '--pp-comp-glob','--pp_comp_glob', type=str, required=False, default = '*',
              help="glob pattern to use for selecting pp component directory names. default '*'")
@click.option('--strict-varlist','--strict_varlist', is_flag=True, default=False,
              help='pass strict_mode flag to fremor varlist')
@click.option('--freq', type=str, default=None,
              help='Temporal frequency string, e.g. monthly, daily. If omitted, use the '
                   'frequencies found in each component\'s Bronx pp directory. Use static '
                   'to map the time-invariant variables in each component\'s static file, '
                   '<component>.static.nc, onto the tables\' fixed (fx) entries instead.')
@click.option('--chunk', type=str, default=None,
              help='Time chunk string, e.g. 5yr, 10yr. If omitted, use the chunks found in each '
                   'component\'s Bronx pp directory.')
@click.option('--grid', type=str, default=None,
              help='Grid label anchor name, e.g. g999, gn. If omitted, use the experiment '
                   'config\'s grid_label or the g999 placeholder.')
@click.option('--overwrite', is_flag=True, default=False,
              help='Overwrite existing variable list files.')
@click.option('--calendar', type=str, default=None,
              help='Calendar type, e.g. noleap, 360_day. If omitted, use the experiment '
                   'config\'s calendar or the noleap placeholder.')
@click.option('--check_freq', is_flag=True, default=False, help=CONFIG_CHECK_FREQ_HELP)
@click.option('--dmget-bin', '--dmget_bin', type=str, default='dmget', show_default=True,
              help='dmget executable name or path. With --freq static, every component\'s static '
                   'file is recalled from tape with it in one batch before being read.')
def config(pp_dir, mip_tables_dir, mip_era, exp_config, output_yaml, output_dir, pp_comp_glob,
           strict_varlist, varlist_dir, freq, chunk, grid, overwrite, calendar, check_freq,
           dmget_bin):
    """
    Generate a CMOR YAML configuration file from a post-processing directory tree.
    Scans pp_dir for components and time-series data, cross-references against MIP tables,
    and writes a YAML configuration that 'fremor yaml' can consume.
    """
    cmor_config_subtool(
        pp_dir=pp_dir,
        mip_tables_dir=mip_tables_dir,
        mip_era=mip_era,
        exp_config=exp_config,
        output_yaml=output_yaml,
        output_dir=output_dir,
        varlist_dir=varlist_dir,
        pp_comp_glob=pp_comp_glob,
        strict_varlist=strict_varlist,
        freq=freq,
        chunk=chunk,
        grid=grid,
        overwrite=overwrite,
        calendar_type=calendar,
        check_freq=check_freq,
        dmget_bin=dmget_bin
    )


@fremor.command()
@click.argument('tables', nargs=-1)
@click.option('-y', '--yamlfile', type=str, required=True,
              help='Self-contained CMOR YAML file, as written by \'fremor config\'. pp_dir, '
                   'the MIP tables directory, the MIP era, and each component\'s variable_list '
                   'path are all derived from it.')
@click.option('--show-mapped', '--show_mapped', is_flag=True, default=False,
              help='Also report variables mapped from exactly one component/diagnostic (one-to-one).')
@click.option('--show-unmapped', '--show_unmapped', is_flag=True, default=False,
              help='List every variable required by the table but not mapped from any '
                   'component. By default only a count is shown, since this list can be very '
                   'long for a sparsely-mapped table; the full list is still always available '
                   'via --json or -o/--output_report.')
@click.option('--show-multi-mapped', '--show_multi_mapped', is_flag=True, default=False,
              help='List every variable mapped from more than one component/diagnostic, with '
                   'each mapping location (and, for CMIP7, its brand), plus every CMIP7 '
                   'multi-brand variable. By default only a count is shown; the full list is '
                   'still always available via --json or -o/--output_report.')
@click.option('--check-inputs', '--check_inputs', is_flag=True, default=False,
              help='For every one-to-one-mapped variable, also check whether its input files '
                   'exist under pp_dir and whether they are staged/disk-resident (best-effort, '
                   'via dmls if available, else a stat-only heuristic -- never reads file '
                   'content), plus a filename-only scan for gaps between chunk date ranges and a '
                   'per-variable time-coverage report (first/last date, years covered, and '
                   'years missing between chunks or relative to the yaml\'s start/stop).')
@click.option('--check-dims', '--check_dims', is_flag=True, default=False,
              help='For every one-to-one-mapped variable, also check whether a representative '
                   'input file\'s vertical dimension matches what the MIP table declares (e.g. '
                   'distinguishing model-level "alevel" output from fixed "plevNN" pressure '
                   'levels), and whether hybrid-sigma variables have their companion .ps.nc '
                   'file present. For CMIP7, checks that lat-lon input grids match the grid label. '
                   'Only inspects one file\'s header per variable.')
@click.option('--check-outputs', '--check_outputs', is_flag=True, default=False,
              help='For every one-to-one-mapped variable, also report whether CMOR has '
                   'actually produced matching output file(s) under the yaml\'s outdir, plus '
                   'a filename-only scan for gaps between output chunks\' date ranges -- i.e. '
                   'what got parsed and what has successfully landed in outdir. Requires the '
                   'yaml\'s directories.outdir to be set. Unlike --check-inputs/--check-dims, reports '
                   'every variable, not just abnormal ones.')
@click.option('--check-attrs', '--check_attrs', is_flag=True, default=False,
              help='For every one-to-one-mapped variable, also check whether a representative '
                   'input file\'s units, cell_methods and cell_measures attributes match what '
                   'the MIP table declares (e.g. catching a variable mapped from the wrong '
                   'diagnostic, or an accumulated field mapped where an instantaneous one is '
                   'expected). cell_measures is compared by measure type (area/volume); for '
                   'CMIP7 a variable missing from CMIP7_cell_measures.json is also flagged. '
                   'Only inspects one file\'s header per variable.')
@click.option('--check-range', '--check_range', is_flag=True, default=False,
              help='For every one-to-one-mapped variable, also check whether a representative '
                   'input file\'s actual data values fall within the MIP table\'s declared '
                   'valid_min/valid_max/ok_min_mean_abs/ok_max_mean_abs. Unlike every other '
                   'check, this reads a file\'s full array of data and can be VERY SLOW for '
                   'large/high-frequency fields. A representative file that is still offline '
                   '(not staged) is skipped rather than triggering a tape retrieval.')
@click.option('--check-exp-config', 'check_exp_config', is_flag=True, default=False,
              help='Also check the yaml\'s exp_json experiment configuration against the '
                   'controlled vocabulary CMOR will load: required attributes, CV terms '
                   '(activity_id, experiment_id, source_id, grid_label, ...), consistency with the '
                   'CV\'s experiment and source entries, license, calendar, and whether '
                   'further_info_url can be written.')
@click.option('--dmls-bin', '--dmls_bin', type=str, default=None,
              help='Path to the dmls binary for the --check-inputs check and for the offline '
                   'check that gates --check-range. If omitted, looks for \'dmls\' on PATH; if '
                   'not found either, falls back to a stat-only residency heuristic.')
@click.option('--json-output','--json_output', '--json', is_flag=True, default=False,
              help='Print the report as JSON instead of a text summary.')
@click.option('-o', '--output-report','--output_report', type=str, default=None,
              help='Optional path to also write the JSON report to.')
def check(tables, yamlfile, show_mapped, show_unmapped, show_multi_mapped, check_inputs,
          check_dims, check_outputs, check_attrs, check_range, check_exp_config, dmls_bin, json_output, output_report):
    """
    Check variable-mapping coverage of varlist files against MIP tables, and optionally
    the actual pp_dir input files those mappings resolve to, and/or the outdir output files
    those mappings have produced.

    For each MIP table in yamlfile's table_targets, reports CMIP variables required
    by the table but not mapped from any component, variables mapped from more than
    one component/diagnostic, and mapped values that don't correspond to any variable
    actually defined in that table. The unmapped/multiply-mapped counts are always shown;
    pass --show-unmapped/--show-multi-mapped to also spell out every variable. For CMIP7, a
    variable whose sources each CMORize to a different brand (resolved from the header of
    each source's first staged pp file) is reported as MULTI-BRAND, not multiply-mapped.

    Pass --check-inputs and/or --check-dims to additionally check, for every one-to-one-mapped
    variable, whether its pp_dir input files are present and staged, and whether their
    vertical dimension matches what the MIP table expects. Pass --check-outputs to report, for
    every one-to-one-mapped variable, whether CMOR has actually produced output for it
    under outdir. Pass --check-attrs to check a representative input file's units,
    cell_methods and cell_measures attributes against what the MIP table declares. Pass
    --check-range to check a representative input file's actual data values against the MIP
    table's valid range -- this reads full file contents and can be very slow, so use it
    sparingly. Pass --check-exp-config
    to check the yaml's experiment configuration JSON against the controlled vocabulary.
    For CMIP7, these file checks also cover each source of a MULTI-BRAND variable, reported
    under its branded name (e.g. ta_tavg-p39-hy-air) against that brand's table entry alone.

    TABLES is an optional list of MIP table names to check, e.g. 'Amon' or
    'Lmon'. Shell-style wildcards are supported, e.g. 'AER*'. If omitted,
    every MIP table in yamlfile's table_targets is checked.
    """
    cmor_check_subtool(
        yamlfile=yamlfile,
        table_patterns=tables,
        show_mapped=show_mapped,
        show_unmapped=show_unmapped,
        show_multi_mapped=show_multi_mapped,
        json_output=json_output,
        output_report=output_report,
        check_staging=check_inputs,
        check_dims=check_dims,
        check_output=check_outputs,
        check_attrs=check_attrs,
        check_range=check_range,
        dmls_bin=dmls_bin,
        check_exp_config=check_exp_config
    )


@fremor.command('map')
@click.argument('tables', nargs=-1)
@click.option('-y', '--yamlfile', type=str, required=True,
              help='Self-contained CMOR YAML file, as written by \'fremor config\'. pp_dir, '
                   'the MIP tables directory, the MIP era, and each component\'s variable_list '
                   'path are all derived from it; mapping edits are staged in memory and only '
                   'written back to the variable_list files referenced there once you save.')
@click.option('--ncinfo-bin', '--ncinfo_bin', type=str, required=False, default=None,
              help='Path to the ncinfo binary for richer NetCDF file previews. If omitted, '
                   'looks for \'ncinfo\' on PATH; if not found either, falls back to a plain '
                   'netCDF4-based preview.')
@click.option('--dmls-bin', '--dmls_bin', type=str, required=False, default=None,
              help='Path to the dmls binary, used to check whether a selected pp file has '
                   'actually been retrieved from tape (\'REG\'/\'DUL\') before previewing it. '
                   'If omitted, looks for \'dmls\' on PATH; if not found either, falls back to '
                   'a stat-only residency heuristic.')
def map_(tables, yamlfile, ncinfo_bin, dmls_bin):
    """
    Open an interactive TUI to review and edit variable-mapping varlist files.

    Shows each selected MIP table as a tree of variables alongside their current mapping
    status (unmapped / mapped / multiply-mapped / unknown, as reported by 'fremor check'),
    and lets you browse time-series files under pp_dir to assign or fix a mapping. When
    selecting a file, its dmls status is checked first: a file not yet retrieved from tape
    shows a "still on tape" message instead of a preview. Otherwise a preview panel shows its
    variable's dimensions/attributes via ncinfo (if available) or netCDF4 as a fallback; the
    preview loads in the background (showing a loading message meanwhile) so the UI stays
    responsive, and switching to another file before it finishes discards the outdated result.

    Pressing 'm'/'d' only stages a mapping/clear in memory ('a' stages a mapping as an extra
    source, keeping the selected one -- e.g. a second CMIP7 brand of a variable), marking the affected node in
    place (a newly (re)mapped variable shows '<- component:local_key', a cleared mapping is
    struck through and labeled '(deleted)') so you can batch edits across many variables
    without the tree collapsing; press 's' to write all staged changes to disk. Press 'q' to
    quit; if there are unsaved staged changes, 'q' warns first and requires a second 'q' to
    confirm quitting without saving.

    TABLES is an optional list of MIP table names to load, e.g. 'Amon' or 'Lmon'. Shell-style
    wildcards are supported, e.g. 'AER*'. If omitted, every MIP table in yamlfile's
    table_targets is loaded.
    """
    cmor_map_subtool(
        yamlfile=yamlfile,
        table_patterns=tables,
        ncinfo_bin=ncinfo_bin,
        dmls_bin=dmls_bin
    )


@fremor.command()
@click.option('-m', '--mip-era', '--mip_era', type=click.Choice(['cmip6', 'cmip6plus', 'cmip7'], case_sensitive=False),
              required=True,
              help='MIP era for the template: cmip6, cmip6plus, or cmip7.')
@click.option('-e', '--exp-config', '--exp_config', type=str, default=None,
              help='Output path for the template experiment-config JSON file. '
                   'When omitted and --tables_dir is also omitted, a default '
                   'filename is used.')
@click.option('-t', '--tables-dir', '--tables_dir', type=str, default=None,
              help='Parent directory under which the MIP table repository will be fetched '
                   'from trusted sources. Omit to skip table retrieval.')
@click.option('--tag', type=str, default=None,
              help='Specific git tag or release for the MIP tables repository.')
@click.option('--fast', is_flag=True, default=False,
              help='Use curl to download a tarball instead of git clone.')
def init(mip_era, exp_config, tables_dir, tag, fast):
    """
    Initialise CMOR resources: write an empty experiment-config JSON template
    and/or fetch MIP tables from trusted sources.
    """
    cmor_init_subtool(
        mip_era=mip_era,
        exp_config=exp_config,
        tables_dir=tables_dir,
        tag=tag,
        fast=fast
    )
